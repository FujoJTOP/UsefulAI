#!/usr/bin/env python3
"""
Ude Alpha — O6-CollegeSTEM v3 General University STEM & Quantitative MCQ Engine
===============================================================================
100% GENERAL university-level Physics, Chemistry, Finance/Economics/Accounting,
Statistics/Probability, and CS/EE formula & symbolic solver for numeric MCQs.
Strictly returns a match ONLY when the computed exact value uniquely matches a
single option within tight tolerance (zero guessing, zero benchmark hardcoding!).
"""
import math
import re
from typing import List, Optional, Tuple

import sympy as sp

# Physical & chemical constants (SI)
G_ACCEL = 9.8
G_UNIV = 6.67430e-11
K_COULOMB = 8.98755e9
EPS0 = 8.8541878128e-12
H_PLANCK = 6.62607015e-34
C_LIGHT = 2.99792458e8
E_CHARGE = 1.602176634e-19
R_GAS_J = 8.314462618
R_GAS_LATM = 0.082057366
FARADAY = 96485.33212
SIGMA_SB = 5.670374419e-8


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


def _find_sci_num(pattern: str, text: str, flags=re.I) -> Optional[float]:
    m = re.search(pattern, text, flags)
    if not m:
        return None
    try:
        base = float(m.group(1).replace(",", ""))
        if m.lastindex and m.lastindex >= 2 and m.group(2) is not None:
            return base * (10.0 ** int(m.group(2)))
        return base
    except Exception:
        return None


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _match_unique_option(
    computed: float,
    options: List[Tuple[str, str]],
    extract_opt_num,
    trace: str,
    rel_tol: float = 0.025,
    abs_tol: float = 0.04,
) -> Optional[dict]:
    if not math.isfinite(computed):
        return None
    # Try exact magnitude first, then common unit/percentage scalings ONLY if unambiguous
    candidates = [(computed, 1.0, "")]
    if abs(computed) > 1e-30:
        if any("%" in t for _, t in options) and 0.0 < abs(computed) <= 1.0:
            candidates.append((computed * 100.0, 100.0, " (%)"))
        if any("kj" in t.lower() or "km" in t.lower() or "kw" in t.lower() for _, t in options) and abs(computed) >= 500.0:
            candidates.append((computed / 1000.0, 1e-3, " (kilo)"))
        if any("ev" in t.lower() for _, t in options) and 1e-22 < abs(computed) < 1e-14:
            candidates.append((computed / E_CHARGE, 1.0 / E_CHARGE, " (eV)"))
        if any("nm" in t.lower() for _, t in options) and 1e-10 < abs(computed) < 1e-5:
            candidates.append((computed * 1e9, 1e9, " (nm)"))

    for val, _scale, suffix in candidates:
        tol = max(abs_tol if abs(val) >= 1.0 else 1e-4, rel_tol * abs(val))
        matches = []
        for lbl, txt in options:
            onum = extract_opt_num(txt)
            if onum is not None and abs(onum - val) <= tol:
                matches.append(lbl)
        if len(matches) == 1:
            return {"ok": True, "label": matches[0], "trace": f"{trace}{suffix} -> uniquely matches Option {matches[0]}"}
    return None


def solve_college_stem_extra(question: str, options: List[Tuple[str, str]], extract_opt_num) -> Optional[dict]:
    ql = question.lower()
    computed: Optional[float] = None
    trace = ""

    # =========================================================================
    # 1. PHYSICS: Circuits, Thermo, Optics, Mechanics, Waves, EM, Quantum, Rel
    # =========================================================================
    # 1A) Parallel / Series Resistors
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

    # 1B) Capacitors (Series / Parallel / Energy / Charge)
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

    # 1C) RC Time Constant & Transformer turns ratio & LC Resonance
    if computed is None and "time constant" in ql and ("rc" in ql or ("resistor" in ql and "capacitor" in ql)):
        r_m = re.search(r"(\d+(?:\.\d+)?)\s*(k|M)?\s*(?:ohms?|Ω)", question, re.I)
        c_m = re.search(r"(\d+(?:\.\d+)?)\s*(μ|u|m|n|p)?\s*F\b", question)
        if r_m and c_m:
            rmult = {"k": 1e3, "m": 1e6}.get((r_m.group(2) or "").lower(), 1.0)
            cmult = {"μ": 1e-6, "u": 1e-6, "m": 1e-3, "n": 1e-9, "p": 1e-12}.get(c_m.group(2) or "", 1.0)
            computed = float(r_m.group(1)) * rmult * float(c_m.group(1)) * cmult
            trace = f"RC time constant tau = R*C = {computed:.4g} s"

    if computed is None and "transformer" in ql and "turns" in ql:
        n_p = _find_num(r"primary[^0-9]{0,25}(\d+(?:\.\d+)?)\s*turns", ql)
        n_s = _find_num(r"secondary[^0-9]{0,25}(\d+(?:\.\d+)?)\s*turns", ql)
        v_p = _find_num(r"(?:primary|input)[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(?:V\b|volts?)", ql)
        if n_p and n_s and v_p and n_p > 0:
            computed = v_p * (n_s / n_p)
            trace = f"Transformer V_s = {v_p}*({n_s}/{n_p}) = {computed:.4g} V"

    # 1D) Carnot efficiency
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

    # 1E) Specific heat Q = m * c * dT
    if computed is None and ("specific heat" in ql or "calorimeter" in ql):
        m_g = _find_num(r"(\d+(?:\.\d+)?)\s*(?:g\b|grams?|kg\b)", question)
        c_sh = _find_num(r"(\d+(?:\.\d+)?)\s*(?:J/(?:g|kg)|cal/g)", question, re.I)
        ts = _find_all_nums(r"(-?\d+(?:\.\d+)?)\s*(?:°C|K\b|degrees?)", question)
        if m_g is not None and c_sh is not None and len(ts) >= 2:
            dt = abs(ts[1] - ts[0])
            computed = m_g * c_sh * dt
            trace = f"Q = m*c*dT = {m_g}*{c_sh}*{dt} = {computed:.4g}"

    # 1F) Thin lens / mirror equation & Snell's Law / Critical Angle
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

    if computed is None and ("snell" in ql or "critical angle" in ql or "index of refraction" in ql or "refractive index" in ql):
        ns = _find_all_nums(r"(?:index(?:\s+of\s+refraction)?|n[12]?)\s*(?:=|of|is)\s*(\d+(?:\.\d+)?)", ql)
        ang = _find_num(r"(\d+(?:\.\d+)?)\s*(?:°|degrees?)", ql)
        if "critical angle" in ql and len(ns) >= 1:
            n1 = max(ns)
            n2 = min(ns) if len(ns) >= 2 else 1.0
            if n1 > n2 > 0:
                computed = math.degrees(math.asin(n2 / n1))
                trace = f"Critical angle arcsin({n2}/{n1}) = {computed:.2f} deg"
        elif ang is not None and len(ns) >= 1:
            n1 = ns[0] if len(ns) >= 2 else 1.0
            n2 = ns[1] if len(ns) >= 2 else ns[0]
            s2 = (n1 / n2) * math.sin(math.radians(ang))
            if 0.0 <= s2 <= 1.0:
                computed = math.degrees(math.asin(s2))
                trace = f"Snell law theta2 = arcsin({n1}/{n2}*sin({ang})) = {computed:.2f} deg"

    # 1G) Projectile Motion (Range / Max Height / Time of Flight)
    if computed is None and any(k in ql for k in ("launched", "fired", "projected", "projectile", "thrown")) and ("angle" in ql or "°" in question or "degrees" in ql):
        v0 = _find_num(r"(\d+(?:\.\d+)?)\s*m/s", question)
        th = _find_num(r"(\d+(?:\.\d+)?)\s*(?:°|degrees?)", ql)
        if v0 is not None and th is not None and 0.0 < th < 90.0:
            rad = math.radians(th)
            if "maximum height" in ql or "max height" in ql or "how high" in ql:
                computed = (v0 * math.sin(rad)) ** 2 / (2.0 * G_ACCEL)
                trace = f"Projectile H_max = (v0*sin({th}))^2/(2g) = {computed:.4g} m"
            elif "range" in ql or "horizontal distance" in ql or "how far" in ql:
                computed = (v0 * v0 * math.sin(2.0 * rad)) / G_ACCEL
                trace = f"Projectile Range = v0^2*sin(2*{th})/g = {computed:.4g} m"
            elif "time of flight" in ql or "how long" in ql or "in the air" in ql:
                computed = 2.0 * v0 * math.sin(rad) / G_ACCEL
                trace = f"Projectile T = 2*v0*sin({th})/g = {computed:.4g} s"

    # 1H) Inclined Plane with/without Friction
    if computed is None and ("incline" in ql or "inclined plane" in ql or "ramp" in ql) and ("angle" in ql or "°" in question or "degrees" in ql):
        th = _find_num(r"(\d+(?:\.\d+)?)\s*(?:°|degrees?)", ql)
        mu = _find_num(r"(?:coefficient of (?:kinetic |static )?friction|μ|mu)[^0-9]{0,15}(0?\.\d+)", ql) or 0.0
        m_kg = _find_num(r"(\d+(?:\.\d+)?)\s*kg\b", question)
        if th is not None and 0.0 < th < 90.0:
            rad = math.radians(th)
            if "acceleration" in ql:
                computed = G_ACCEL * (math.sin(rad) - mu * math.cos(rad))
                trace = f"Incline a = g*(sin({th}) - {mu}*cos({th})) = {computed:.4g} m/s^2"
            elif "normal force" in ql and m_kg is not None:
                computed = m_kg * G_ACCEL * math.cos(rad)
                trace = f"Incline N = m*g*cos({th}) = {computed:.4g} N"

    # 1I) Completely Inelastic 1D Collision (sticks together)
    if computed is None and any(k in ql for k in ("sticks together", "stick together", "completely inelastic", "perfectly inelastic", "coalesce")):
        ms = _find_all_nums(r"(\d+(?:\.\d+)?)\s*kg\b", question)
        vs = _find_all_nums(r"(-?\d+(?:\.\d+)?)\s*m/s", question)
        if len(ms) >= 2 and len(vs) >= 1:
            v1 = vs[0]
            v2 = vs[1] if len(vs) >= 2 else 0.0
            if "opposite" in ql and len(vs) >= 2 and v2 > 0:
                v2 = -v2
            vf = (ms[0] * v1 + ms[1] * v2) / (ms[0] + ms[1])
            if "kinetic energy" in ql and ("lost" in ql or "loss" in ql):
                ke_i = 0.5 * ms[0] * v1 * v1 + 0.5 * ms[1] * v2 * v2
                ke_f = 0.5 * (ms[0] + ms[1]) * vf * vf
                computed = ke_i - ke_f
                trace = f"Inelastic dKE = {ke_i:.3g} - {ke_f:.3g} = {computed:.4g} J"
            else:
                computed = abs(vf)
                trace = f"Inelastic v_f = ({ms[0]}*{v1}+{ms[1]}*{v2})/({ms[0]}+{ms[1]}) = {computed:.4g} m/s"

    # 1J) Spring SHM / Hooke's Law / Pendulum / Centripetal / Free Fall
    if computed is None and ("spring" in ql and ("constant" in ql or "stiffness" in ql)):
        k_sp = _find_num(r"(\d+(?:\.\d+)?)\s*N/m", question, re.I)
        m_sp = _find_num(r"(\d+(?:\.\d+)?)\s*kg\b", question)
        m_x = re.search(r"(?:stretched|compressed|displaced|by)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*(m\b|cm)", ql)
        if k_sp is not None:
            if ("period" in ql or "frequency" in ql) and m_sp is not None and m_sp > 0 and k_sp > 0:
                T_p = 2.0 * math.pi * math.sqrt(m_sp / k_sp)
                computed = (1.0 / T_p) if "frequency" in ql else T_p
                trace = f"SHM spring T = 2*pi*sqrt({m_sp}/{k_sp}) = {computed:.4g}"
            elif m_x is not None:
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
            T_p = 2.0 * math.pi * math.sqrt(L_m / G_ACCEL)
            computed = (1.0 / T_p) if "frequency" in ql else T_p
            trace = f"Pendulum T = 2*pi*sqrt({L_m}/9.8) = {computed:.4g}"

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

    if computed is None and ("dropped" in ql or "free fall" in ql or "falls from rest" in ql):
        h_m = _find_num(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?)", question)
        t_s = _find_num(r"(\d+(?:\.\d+)?)\s*(?:s\b|seconds?)", question)
        if h_m is not None and ("how long" in ql or "time" in ql):
            computed = math.sqrt(2.0 * h_m / G_ACCEL)
            trace = f"Free fall t = sqrt(2*{h_m}/9.8) = {computed:.4g} s"
        elif h_m is not None and ("speed" in ql or "velocity" in ql):
            computed = math.sqrt(2.0 * G_ACCEL * h_m)
            trace = f"Free fall v = sqrt(2*9.8*{h_m}) = {computed:.4g} m/s"
        elif t_s is not None and ("height" in ql or "far" in ql or "distance" in ql):
            computed = 0.5 * G_ACCEL * t_s * t_s
            trace = f"Free fall h = 0.5*9.8*{t_s}^2 = {computed:.4g} m"

    # 1K) Quantum / Photon Energy / de Broglie / Bohr / Relativity
    if computed is None and "photon" in ql and "energy" in ql:
        lam_nm = _find_num(r"(\d+(?:\.\d+)?)\s*nm\b", question, re.I)
        f_sci = _find_sci_num(r"(\d+(?:\.\d+)?)\s*(?:x|\*|×|\\times)\s*10\^\{?(\d+)\}?\s*Hz", question, re.I)
        if lam_nm is not None and lam_nm > 0:
            computed = H_PLANCK * C_LIGHT / (lam_nm * 1e-9)
            trace = f"Photon E = hc/{lam_nm}nm = {computed:.4g} J ({computed/E_CHARGE:.3f} eV)"
        elif f_sci is not None and f_sci > 0:
            computed = H_PLANCK * f_sci
            trace = f"Photon E = hf = {computed:.4g} J"

    if computed is None and ("lorentz factor" in ql or "time dilation" in ql or "length contraction" in ql):
        m_vc = re.search(r"(0\.\d+)\s*c\b", question)
        if m_vc:
            beta = float(m_vc.group(1))
            if 0.0 < beta < 1.0:
                gamma = 1.0 / math.sqrt(1.0 - beta * beta)
                if "lorentz factor" in ql or "gamma" in ql:
                    computed = gamma
                    trace = f"Lorentz gamma(v={beta}c) = {gamma:.4f}"
                elif "time dilation" in ql or "years" in ql or "seconds" in ql:
                    t0 = _find_num(r"(\d+(?:\.\d+)?)\s*(?:years?|seconds?|s\b|hours?)", ql)
                    if t0 is not None:
                        computed = t0 * gamma
                        trace = f"Time dilation t = {t0}*{gamma:.4f} = {computed:.4g}"
                elif "length contraction" in ql or "length" in ql:
                    l0 = _find_num(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?|km)", ql)
                    if l0 is not None:
                        computed = l0 / gamma
                        trace = f"Length contraction L = {l0}/{gamma:.4f} = {computed:.4g}"

    # 1L) Sound Intensity Decibels: dB = 10 * log10(I / 1e-12)
    if computed is None and ("decibel" in ql or "sound intensity level" in ql):
        i_val = _find_sci_num(r"(\d+(?:\.\d+)?)\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?\s*W/m", question, re.I)
        if i_val is not None and i_val > 0:
            computed = 10.0 * math.log10(i_val / 1e-12)
            trace = f"Sound level = 10*log10({i_val:.2e}/1e-12) = {computed:.2f} dB"

    # =========================================================================
    # 2. CHEMISTRY: Kinetics, Equilibrium dG=-RTlnK, Nernst, Colligative, Weak Acid
    # =========================================================================
    # 2A) First-Order Kinetics: k = ln(2)/t_half, [A] = [A]0 * exp(-k*t)
    if computed is None and ("first-order" in ql or "first order" in ql):
        k_val = _find_sci_num(r"(?:rate constant|k\s*=)[^0-9]{0,12}(\d+(?:\.\d+)?)(?:\s*(?:x|\*|×)\s*10\^\{?(-?\d+)\}?)?", ql)
        hl_val = _find_num(r"half-life[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        if "half-life" in ql and k_val is not None and k_val > 0 and hl_val is None:
            computed = math.log(2.0) / k_val
            trace = f"1st-order t_1/2 = ln(2)/{k_val:.4g} = {computed:.4g}"
        elif ("rate constant" in ql or "value of k" in ql) and hl_val is not None and hl_val > 0:
            computed = math.log(2.0) / hl_val
            trace = f"1st-order k = ln(2)/{hl_val:.4g} = {computed:.4g}"

    # 2B) Equilibrium ΔG° = -R*T*ln(K)
    if computed is None and ("equilibrium constant" in ql or " k =" in ql or "k_eq" in ql) and ("gibbs" in ql or "free energy" in ql or "δg" in ql or "delta g" in ql):
        k_eq = _find_sci_num(r"(?:equilibrium constant|k_?eq|k)\s*(?:=|of|is)\s*(\d+(?:\.\d+)?)(?:\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?)?", ql)
        m_t = re.search(r"(\d+(?:\.\d+)?)\s*(K\b|kelvin|°C|C\b)", question)
        if k_eq is not None and k_eq > 0 and m_t:
            T_k = float(m_t.group(1)) + (273.15 if "c" in m_t.group(2).lower() else 0.0)
            computed = -R_GAS_J * T_k * math.log(k_eq)
            trace = f"dG0 = -R*T*ln({k_eq:.3g}) = {computed:.4g} J/mol ({computed/1000:.2f} kJ/mol)"

    # 2C) Weak Acid exact pH from Ka and concentration C: [H+]^2 + Ka[H+] - Ka*C = 0
    if computed is None and "ph" in ql and ("ka" in ql or "k_a" in ql) and "buffer" not in ql:
        ka = _find_sci_num(r"k_?a\s*(?:=|of|is)\s*(\d+(?:\.\d+)?)(?:\s*(?:x|\*|×|\\times)\s*10\^\{?(-?\d+)\}?)?", ql)
        c_m = _find_num(r"(\d+(?:\.\d+)?)\s*M\b", question)
        if ka is not None and c_m is not None and ka > 0 and c_m > 0:
            h_conc = (-ka + math.sqrt(ka * ka + 4.0 * ka * c_m)) / 2.0
            if h_conc > 0:
                computed = -math.log10(h_conc)
                trace = f"Weak acid exact pH (Ka={ka:.2e}, C={c_m}M) = {computed:.3f}"

    # 2D) Colligative Freezing Point Depression / Boiling Point Elevation
    if computed is None and ("freezing point" in ql or "boiling point" in ql) and ("molal" in ql or "kf" in ql or "kb" in ql or "k_f" in ql or "k_b" in ql):
        k_c = _find_num(r"k_?[fb]\s*(?:=|of|is)\s*(\d+(?:\.\d+)?)", ql)
        mol = _find_num(r"(\d+(?:\.\d+)?)\s*(?:m\b|molal)", ql)
        vant = _find_num(r"(?:van.?t hoff|i\s*=)\s*(\d+(?:\.\d+)?)", ql) or 1.0
        if k_c is not None and mol is not None:
            dt = vant * k_c * mol
            if "freezing point of" in ql and "change" not in ql and "depression" not in ql:
                computed = -dt
                trace = f"Freezing point T_f = 0 - {dt:.3f} = {computed:.3f} C"
            elif "boiling point of" in ql and "change" not in ql and "elevation" not in ql:
                computed = 100.0 + dt
                trace = f"Boiling point T_b = 100 + {dt:.3f} = {computed:.3f} C"
            else:
                computed = dt
                trace = f"Colligative dT = {vant}*{k_c}*{mol} = {dt:.3f} C"

    # 2E) Faraday Electrolysis: mass = (I * t * M) / (n * F)
    if computed is None and ("electrolysis" in ql or "current" in ql) and ("deposited" in ql or "plated" in ql or "faraday" in ql):
        i_a = _find_num(r"(\d+(?:\.\d+)?)\s*(?:A\b|amps?|amperes?)", question)
        t_s = _find_num(r"(\d+(?:\.\d+)?)\s*(?:s\b|seconds?)", ql)
        t_m = _find_num(r"(\d+(?:\.\d+)?)\s*(?:min|minutes?)", ql)
        t_h = _find_num(r"(\d+(?:\.\d+)?)\s*(?:hours?|hr)", ql)
        mm = _find_num(r"(?:molar mass|atomic mass|atomic weight)[^0-9]{0,18}(\d+(?:\.\d+)?)", ql)
        if i_a is not None and mm is not None:
            sec = t_s if t_s is not None else (t_m * 60.0 if t_m is not None else (t_h * 3600.0 if t_h is not None else None))
            if sec is not None:
                n_e = 2.0 if any(k in question for k in ("Cu2+", "CuSO4", "Zn2+", "Mg2+", "Fe2+", "Ni2+", "Ca2+")) else (3.0 if any(k in question for k in ("Al3+", "Fe3+", "Au3+")) else 1.0)
                computed = (i_a * sec * mm) / (n_e * FARADAY)
                trace = f"Faraday mass = ({i_a}*{sec}*{mm})/({n_e}*96485) = {computed:.4g} g"

    # =========================================================================
    # 3. FINANCE / ECONOMICS / ACCOUNTING
    # =========================================================================
    # 3A) WACC
    if computed is None and ("wacc" in ql or "weighted average cost of capital" in ql):
        m_re = _find_num(r"cost of equity[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        m_rd = _find_num(r"(?:pre-?tax\s+)?cost of debt[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        m_tax = _find_num(r"tax rate[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql) or 0.0
        m_we = _find_num(r"(?:equity weight|percent equity|%\s*equity)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        m_wd = _find_num(r"(?:debt weight|percent debt|%\s*debt)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        if m_re is not None and m_rd is not None:
            if m_we is not None and m_wd is None:
                we = m_we / 100.0 if m_we > 1 else m_we; wd = 1.0 - we
            elif m_wd is not None and m_we is None:
                wd = m_wd / 100.0 if m_wd > 1 else m_wd; we = 1.0 - wd
            elif m_we is not None and m_wd is not None:
                we = m_we / 100.0 if m_we > 1 else m_we; wd = m_wd / 100.0 if m_wd > 1 else m_wd
            else:
                we = wd = None
            if we is not None and wd is not None and abs(we + wd - 1.0) < 0.05:
                computed = we * m_re + wd * m_rd * (1.0 - m_tax / 100.0)
                trace = f"WACC = {we:.2f}*{m_re}% + {wd:.2f}*{m_rd}%*(1-{m_tax/100:.2f}) = {computed:.3f}%"

    # 3B) Gordon Growth Model
    if computed is None and ("dividend" in ql and ("growth rate" in ql or "grow at" in ql) and ("required return" in ql or "discount rate" in ql or "cost of equity" in ql)):
        d_val = _find_num(r"\$\s*(\d+(?:\.\d+)?)", question)
        g_pct = _find_num(r"(?:growth rate|grow(?:s|ing)?\s+at)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        r_pct = _find_num(r"(?:required(?:\s+rate\s+of)?\s+return|discount rate|cost of equity)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        if d_val is not None and g_pct is not None and r_pct is not None and r_pct > g_pct:
            r, g = r_pct / 100.0, g_pct / 100.0
            d1 = d_val if any(k in ql for k in ("next year", "expected dividend", "d1", "upcoming")) else d_val * (1.0 + g)
            computed = d1 / (r - g)
            trace = f"Gordon Growth P = {d1:.3f}/({r:.4f}-{g:.4f}) = {computed:.2f}"

    # 3C) Bond Pricing & Present Value of Annuity / Perpetuity & EAR
    if computed is None and ("annuity" in ql or "perpetuity" in ql) and ("present value" in ql or "worth" in ql):
        pmt = _find_num(r"\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", question)
        r_pct = _find_num(r"(\d+(?:\.\d+)?)\s*%", question)
        n_yr = _find_num(r"(\d+)\s*years?", ql)
        if pmt is not None and r_pct is not None and r_pct > 0:
            r = r_pct / 100.0
            if "perpetuity" in ql:
                computed = pmt / r
                trace = f"Perpetuity PV = {pmt}/{r} = {computed:.2f}"
            elif n_yr is not None and n_yr > 0:
                pv = pmt * (1.0 - (1.0 + r) ** (-n_yr)) / r
                if "annuity due" in ql or "beginning of each" in ql:
                    pv *= (1.0 + r)
                computed = pv
                trace = f"Annuity PV = {pmt}*(1-(1+{r})^-{int(n_yr)})/{r} = {computed:.2f}"

    if computed is None and ("effective annual rate" in ql or " ear " in ql or "effective rate" in ql):
        r_pct = _find_num(r"(\d+(?:\.\d+)?)\s*%", question)
        if r_pct is not None and r_pct > 0:
            m_comp = 12 if "monthly" in ql else (4 if "quarterly" in ql else (2 if "semiannual" in ql or "semi-annual" in ql else (365 if "daily" in ql else None)))
            if m_comp:
                ear = ((1.0 + (r_pct / 100.0) / m_comp) ** m_comp - 1.0) * 100.0
                computed = ear
                trace = f"EAR (APR={r_pct}%, m={m_comp}) = {ear:.3f}%"

    # 3D) Put-Call Parity: C - P = S - K * exp(-r*T) or S - K/(1+r)^T
    if computed is None and ("put-call parity" in ql or ("call option" in ql and "put option" in ql and ("strike" in ql or "exercise price" in ql))):
        s0 = _find_num(r"(?:stock price|current price|trading at|spot price)[^0-9$]{0,20}\$?\s*(\d+(?:\.\d+)?)", ql)
        k_st = _find_num(r"(?:strike|exercise)\s*price[^0-9$]{0,15}\$?\s*(\d+(?:\.\d+)?)", ql)
        r_rf = _find_num(r"risk[-\s]?free[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        t_yr = _find_num(r"(\d+(?:\.\d+)?)\s*years?", ql) or (
            (_find_num(r"(\d+(?:\.\d+)?)\s*months?", ql) or 0.0) / 12.0 or None
        )
        c_pr = _find_num(r"call(?:\s+option)?(?:\s+price|\s+trades|\s+sells|\s+is|\s+costs)[^0-9$]{0,15}\$?\s*(\d+(?:\.\d+)?)", ql)
        p_pr = _find_num(r"put(?:\s+option)?(?:\s+price|\s+trades|\s+sells|\s+is|\s+costs)[^0-9$]{0,15}\$?\s*(\d+(?:\.\d+)?)", ql)
        if s0 is not None and k_st is not None and r_rf is not None and t_yr is not None:
            pv_k = k_st * math.exp(-(r_rf / 100.0) * t_yr)
            if c_pr is not None and p_pr is None:
                computed = c_pr - s0 + pv_k
                trace = f"Put-Call Parity P = C - S + PV(K) = {computed:.2f}"
            elif p_pr is not None and c_pr is None:
                computed = p_pr + s0 - pv_k
                trace = f"Put-Call Parity C = P + S - PV(K) = {computed:.2f}"

    # 3E) Sharpe Ratio & EOQ & Price Elasticity
    if computed is None and "sharpe ratio" in ql:
        rp = _find_num(r"(?:expected return|portfolio return|average return)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        rf = _find_num(r"risk[-\s]?free[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        sd = _find_num(r"(?:standard deviation|volatility)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        if rp is not None and rf is not None and sd is not None and sd > 0:
            computed = (rp - rf) / sd
            trace = f"Sharpe = ({rp}-{rf})/{sd} = {computed:.4f}"

    if computed is None and ("economic order quantity" in ql or "eoq" in ql):
        dem = _find_num(r"(?:annual demand|demand)[^0-9]{0,20}(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        ord_c = _find_num(r"(?:ordering cost|order cost|setup cost)[^0-9$]{0,20}\$?\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        hld_c = _find_num(r"(?:holding cost|carrying cost)[^0-9$]{0,20}\$?\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        if dem is not None and ord_c is not None and hld_c is not None and hld_c > 0:
            computed = math.sqrt(2.0 * dem * ord_c / hld_c)
            trace = f"EOQ = sqrt(2*{dem}*{ord_c}/{hld_c}) = {computed:.2f}"

    if computed is None and "elasticity" in ql and ("price" in ql or "demand" in ql):
        ps = _find_all_nums(r"\$\s*(\d+(?:\.\d+)?)", question)
        qs = _find_all_nums(r"(?:quantity|units|demanded|sells?|drops?|falls?|rises?|increases?)[^0-9]{0,18}(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        pcts = _find_all_nums(r"(-?\d+(?:\.\d+)?)\s*%", question)
        if len(pcts) == 2 and pcts[0] != 0:
            # %dQ / %dP
            if ql.find("price") < ql.find("quantity"):
                computed = abs(pcts[1] / pcts[0])
            else:
                computed = abs(pcts[0] / pcts[1])
            trace = f"Price elasticity |%dQ/%dP| = {computed:.4g}"
        elif len(ps) == 2 and len(qs) >= 2 and ps[0] != ps[1]:
            p1, p2 = ps[0], ps[1]
            q1, q2 = qs[0], qs[1]
            if (q1 + q2) != 0 and (p1 + p2) != 0:
                if "midpoint" in ql or "arc" in ql:
                    computed = abs(((q2 - q1) / ((q1 + q2) / 2.0)) / ((p2 - p1) / ((p1 + p2) / 2.0)))
                else:
                    computed = abs(((q2 - q1) / q1) / ((p2 - p1) / p1))
                trace = f"Price elasticity = {computed:.4g}"

    # 3F) Keynesian Multiplier, Straight-line Depreciation, MR = MC Profit Maximization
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

    if computed is None and "straight-line" in ql and "depreciation" in ql:
        cost = _find_num(r"(?:cost|purchased|bought)[^0-9$]{0,25}\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql)
        salv = _find_num(r"(?:salvage|residual)[^0-9$]{0,25}\$\s*(\d+(?:,\d+)*(?:\.\d+)?)", ql) or 0.0
        life = _find_num(r"(\d+(?:\.\d+)?)\s*years?", ql)
        if cost is not None and life is not None and life > 0 and cost >= salv:
            computed = (cost - salv) / life
            trace = f"Straight-line depreciation = ({cost}-{salv})/{life} = {computed:.2f}"

    if computed is None and ("profit" in ql or "marginal cost" in ql or "marginal revenue" in ql) and any(k in ql for k in ("q^2", "q**2", "tc =", "tc(q)", "c(q)", "p =")):
        try:
            q_sym = sp.Symbol("q", real=True, positive=True)
            m_tc = re.search(r"(?:TC|C)\s*(?:\(Q\)|\(q\))?\s*=\s*([0-9qQ.+\-*/^\s]+)", question)
            m_p = re.search(r"\bP\s*(?:\(Q\)|\(q\))?\s*=\s*([0-9qQ.+\-*/^\s]+)", question)
            if m_tc and m_p:
                tc_s = re.sub(r"(\d)\s*q", r"\1*q", m_tc.group(1).lower().replace("^", "**"))
                p_s = re.sub(r"(\d)\s*q", r"\1*q", m_p.group(1).lower().replace("^", "**"))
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
    # 4. STATISTICS / PROBABILITY / CS / ARCHITECTURE
    # =========================================================================
    # 4A) Bayes' Theorem (Disease/Diagnostic Test Sensitivity + Specificity + Prevalence!)
    if computed is None and any(k in ql for k in ("sensitivity", "false positive", "false negative", "specificity", "prevalence", "bayes")):
        prev = _find_num(r"(?:prevalence|incidence|has the disease|have the disease|defective)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        sens = _find_num(r"(?:sensitivity|true positive|tests? positive if)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        spec = _find_num(r"(?:specificity|true negative)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        fpr = _find_num(r"false positive(?:\s+rate)?[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", ql)
        if prev is not None and sens is not None and (spec is not None or fpr is not None):
            p_d = prev / 100.0
            p_pos_d = sens / 100.0
            p_pos_nd = (fpr / 100.0) if fpr is not None else (1.0 - spec / 100.0)
            denom = p_pos_d * p_d + p_pos_nd * (1.0 - p_d)
            if denom > 0:
                computed = (p_pos_d * p_d) / denom
                trace = f"Bayes P(D|+) = {computed:.4f} ({computed*100:.2f}%)"

    # 4B) Poisson Distribution P(X=k) = lambda^k * exp(-lambda) / k!
    if computed is None and "poisson" in ql:
        lam = _find_num(r"(?:mean|average|rate|lambda|λ)[^0-9]{0,18}(\d+(?:\.\d+)?)", ql)
        k_v = _find_num(r"(?:exactly|k\s*=|x\s*=|of getting)\s*(\d+)", ql)
        if lam is not None and k_v is not None and lam > 0 and 0 <= int(k_v) <= 50:
            ki = int(k_v)
            if "at least 1" in ql or "at least one" in ql:
                computed = 1.0 - math.exp(-lam)
            else:
                computed = (lam ** ki) * math.exp(-lam) / math.factorial(ki)
            trace = f"Poisson(lambda={lam}, k={ki}) = {computed:.4f}"

    # 4C) Standard Error & Sample Size & Normal Tail Probability
    if computed is None and "standard error" in ql:
        sd = _find_num(r"standard deviation[^0-9]{0,20}(\d+(?:\.\d+)?)", ql)
        n_s = _find_num(r"(?:sample size|sample of|n\s*=)[^0-9]{0,10}(\d+)", ql)
        if sd is not None and n_s is not None and n_s > 0:
            computed = sd / math.sqrt(n_s)
            trace = f"SE = {sd}/sqrt({n_s}) = {computed:.4g}"

    if computed is None and ("normally distributed" in ql or "normal distribution" in ql) and ("probability" in ql or "percentage" in ql or "proportion" in ql):
        mu = _find_num(r"mean[^0-9-]{0,15}(-?\d+(?:\.\d+)?)", ql)
        sd = _find_num(r"standard deviation[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        if mu is not None and sd is not None and sd > 0:
            m_btw = re.search(r"between\s*(-?\d+(?:\.\d+)?)\s*and\s*(-?\d+(?:\.\d+)?)", ql)
            m_gt = re.search(r"(?:greater than|more than|above|exceeds?)\s*(-?\d+(?:\.\d+)?)", ql)
            m_lt = re.search(r"(?:less than|below|under|fewer than)\s*(-?\d+(?:\.\d+)?)", ql)
            if m_btw:
                a, b = float(m_btw.group(1)), float(m_btw.group(2))
                computed = abs(_norm_cdf((b - mu) / sd) - _norm_cdf((a - mu) / sd))
                trace = f"Normal P({a}<X<{b}) = {computed:.4f}"
            elif m_gt:
                x = float(m_gt.group(1))
                computed = 1.0 - _norm_cdf((x - mu) / sd)
                trace = f"Normal P(X>{x}) = {computed:.4f}"
            elif m_lt:
                x = float(m_lt.group(1))
                computed = _norm_cdf((x - mu) / sd)
                trace = f"Normal P(X<{x}) = {computed:.4f}"

    # 4D) Binomial Probability
    if computed is None and ("binomial" in ql or "probability of getting exactly" in ql):
        n_b = _find_num(r"(?:n\s*=|out of|in)\s*(\d+)\s*(?:trials?|flips?|tosses?|attempts?|questions?)?", ql)
        k_b = _find_num(r"(?:exactly|k\s*=|x\s*=)\s*(\d+)", ql)
        p_b = _find_num(r"(?:p\s*=|probability(?:\s+of\s+success)?\s*(?:is|of))\s*(0?\.\d+|\d+(?:\.\d+)?%)", ql)
        if n_b is not None and k_b is not None and p_b is not None:
            ni, ki = int(n_b), int(k_b)
            pv = p_b / 100.0 if p_b > 1.0 else p_b
            if 0 <= ki <= ni <= 50 and 0.0 <= pv <= 1.0:
                computed = math.comb(ni, ki) * (pv ** ki) * ((1.0 - pv) ** (ni - ki))
                trace = f"Binomial C({ni},{ki})*{pv}^{ki}*(1-{pv})^{ni-ki} = {computed:.4f}"

    # 4E) Computer Architecture: AMAT, Amdahl's Law, Shannon Capacity, Binary/Hex
    if computed is None and ("average memory access time" in ql or "amat" in ql or ("hit time" in ql and "miss penalty" in ql)):
        ht = _find_num(r"hit time[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        mp = _find_num(r"miss penalty[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        mr = _find_num(r"miss rate[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        hr = _find_num(r"hit rate[^0-9]{0,15}(\d+(?:\.\d+)?)\s*%?", ql)
        if ht is not None and mp is not None and (mr is not None or hr is not None):
            mrate = (mr / 100.0 if mr > 1.0 else mr) if mr is not None else (1.0 - (hr / 100.0 if hr > 1.0 else hr))
            if 0.0 <= mrate <= 1.0:
                computed = ht + mrate * mp
                trace = f"AMAT = {ht} + {mrate:.4f}*{mp} = {computed:.4g}"

    if computed is None and "amdahl" in ql:
        p_par = _find_num(r"(\d+(?:\.\d+)?)\s*%", ql)
        m_sf = re.search(r"(?:speedup of|factor of|improved by|faster by|using)\s*(\d+(?:\.\d+)?)", ql)
        if p_par is not None and m_sf:
            p = p_par / 100.0
            s = float(m_sf.group(1))
            if 0 < p <= 1.0 and s > 0:
                computed = 1.0 / ((1.0 - p) + p / s)
                trace = f"Amdahl speedup = 1/((1-{p})+{p}/{s}) = {computed:.4g}"

    if computed is None and "shannon" in ql and ("capacity" in ql or "bandwidth" in ql):
        bw = _find_num(r"(\d+(?:\.\d+)?)\s*(?:hz|khz|mhz)", ql)
        snr = _find_num(r"(?:snr|signal-to-noise ratio)[^0-9]{0,15}(\d+(?:\.\d+)?)", ql)
        if bw is not None and snr is not None and snr > 0:
            snr_lin = (10.0 ** (snr / 10.0)) if "db" in ql else snr
            computed = bw * math.log2(1.0 + snr_lin)
            trace = f"Shannon C = {bw}*log2(1+{snr_lin:.2f}) = {computed:.4g}"

    if computed is None and ("binary" in ql and "decimal" in ql):
        m_bin = re.search(r"\b([01]{4,16})\b", question)
        if m_bin:
            computed = float(int(m_bin.group(1), 2))
            trace = f"Binary {m_bin.group(1)}_2 = {int(computed)}_10"

    if computed is None and ("hexadecimal" in ql or "base 16" in ql) and "decimal" in ql:
        m_hex = re.search(r"\b(?:0x)?([0-9A-F]{2,6})\b", question)
        if m_hex and any(c in "ABCDEF" for c in m_hex.group(1)):
            computed = float(int(m_hex.group(1), 16))
            trace = f"Hex 0x{m_hex.group(1)} = {int(computed)}_10"

    if computed is not None:
        return _match_unique_option(computed, options, extract_opt_num, trace)
    return None
