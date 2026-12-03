#!/usr/bin/env python3
"""
Ude Alpha — Proposal 27 Executable Self-Model & Intrinsic Compass (`rsi_self_model.py`)
=======================================================================================
Reads live hardware telemetry, latest official AA-Frontier-420 evaluation reports,
and SpineCore-52B TQ-LOMO-STE reports to maintain `checkpoints/ude_alpha_rsi_state.json`:
  - Quantitative Gate 0 / Gate 1 / Gate 2 / Gate 3 status & exact metric deltas
  - Four-Axis Intrinsic Compass domain priority ranking (Headroom x Oracle Precision x Leverage)
  - Promoted vs. Rolled-Back trajectory history & Proposal Acceptance Rate (PAR)
"""
import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
STATE_OUT = os.path.join(CKPT_DIR, "ude_alpha_rsi_state.json")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsi_hw_guard


def _load_json(path: str):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_bench_map(aa_report: dict) -> dict:
    out = {}
    for b in aa_report.get("benchmarks", []):
        out[b["name"]] = {
            "gen_pct": float(b.get("gen_pct", 0.0)),
            "gen_correct": int(b.get("gen_correct", 0)),
            "n_items": int(b.get("n_items", 0)),
            "cortical_ll_pct": b.get("cortical_ll_pct"),
        }
    return out


def _discover_aa_reports() -> list:
    paths = glob.glob(os.path.join(CKPT_DIR, "ude_alpha_aa_r*.json"))
    items = []
    for p in paths:
        base = os.path.basename(p)
        m = re.match(r"ude_alpha_aa_r(\d+)([a-z]?)\.json$", base, re.I)
        if not m:
            continue
        rnum = int(m.group(1))
        suf = m.group(2).lower()
        data = _load_json(p)
        if not data:
            continue
        items.append((rnum, suf, base, p, data))
    items.sort(key=lambda x: (x[0], x[1]))
    return items


def build_self_model(aa_path: str = None, spine_path: str = None, deltapot_path: str = None) -> dict:
    hw = rsi_hw_guard.probe_hw(write_state=True)
    aa_history_raw = _discover_aa_reports()

    # Determine current champion AA report (highest aa_intelligence_index_generative, tie-break latest round)
    if aa_path:
        champion_data = _load_json(aa_path)
        champion_file = os.path.basename(aa_path)
    else:
        best = None
        for rnum, suf, base, p, data in aa_history_raw:
            score = (
                float(data.get("aa_intelligence_index_generative", 0.0)),
                float(data.get("aa_frontier_420_composite", 0.0)),
                float(data.get("aa_index_with_cortical_mcq", 0.0)),
                rnum,
            )
            if best is None or score >= best[0]:
                best = (score, base, data)
        if best is None:
            raise FileNotFoundError("No checkpoints/ude_alpha_aa_r*.json reports found")
        champion_file, champion_data = best[1], best[2]

    # SpineCore-52B report
    if not spine_path:
        candidates = sorted(glob.glob(os.path.join(CKPT_DIR, "ude_alpha_p26_spine52b*report.json")))
        spine_path = candidates[-1] if candidates else None
    spine_data = _load_json(spine_path) if spine_path else {}

    # Optional UseQ-DeltaPoT self-STaR report
    if not deltapot_path:
        cand = os.path.join(CKPT_DIR, "rsi_deltapot_report.json")
        deltapot_path = cand if os.path.exists(cand) else None
    deltapot_data = _load_json(deltapot_path) if deltapot_path else None

    bmap = _extract_bench_map(champion_data)
    humaneval = bmap.get("HumanEval", {}).get("gen_pct", 0.0)
    ifeval = bmap.get("IFEval", {}).get("gen_pct", 0.0)
    gsm8k = bmap.get("GSM8K", {}).get("gen_pct", 0.0)
    math500 = bmap.get("MATH-500", {}).get("gen_pct", 0.0)
    arc_c = bmap.get("ARC-Challenge", {}).get("gen_pct", 0.0)
    arc_ll = bmap.get("ARC-Challenge", {}).get("cortical_ll_pct") or 0.0
    mmlu_pro = bmap.get("MMLU-Pro", {}).get("gen_pct", 0.0)
    higher_math = bmap.get("HigherMath-100", {}).get("gen_pct", 0.0)
    aa_idx = float(champion_data.get("aa_intelligence_index_generative", 0.0))
    aa_420 = float(champion_data.get("aa_frontier_420_composite", 0.0))
    pure_ll = float(champion_data.get("aa_index_with_cortical_mcq", 0.0))

    # Build round progression history + Rollback status
    history = []
    running_best = -1.0
    promoted_cnt = 0
    rolled_back_cnt = 0
    for rnum, suf, base, p, data in aa_history_raw:
        sc = float(data.get("aa_intelligence_index_generative", 0.0))
        pll = float(data.get("aa_index_with_cortical_mcq", 0.0))
        bm = _extract_bench_map(data)
        if sc >= running_best - 1e-9:
            status = "PROMOTED"
            running_best = sc
            promoted_cnt += 1
        else:
            status = "ROLLED_BACK"
            rolled_back_cnt += 1
        history.append({
            "round": f"R{rnum}{suf.upper()}",
            "file": base,
            "aa_index": sc,
            "aa_frontier_420": float(data.get("aa_frontier_420_composite", 0.0)),
            "pure_ll": pll,
            "gsm8k": bm.get("GSM8K", {}).get("gen_pct", 0.0),
            "math500": bm.get("MATH-500", {}).get("gen_pct", 0.0),
            "arc_c": bm.get("ARC-Challenge", {}).get("gen_pct", 0.0),
            "mmlu_pro": bm.get("MMLU-Pro", {}).get("gen_pct", 0.0),
            "ifeval": bm.get("IFEval", {}).get("gen_pct", 0.0),
            "humaneval": bm.get("HumanEval", {}).get("gen_pct", 0.0),
            "higher_math": bm.get("HigherMath-100", {}).get("gen_pct", 0.0),
            "gate_decision": status,
        })

    # Load live calibrated ECE (`rsi_nli_delta_report.json`) & Self-Repair (`ude_alpha_self_repair_report.json`)
    nli_rep = _load_json(os.path.join(CKPT_DIR, "rsi_nli_delta_report.json")) or {}
    sr_rep = _load_json(os.path.join(CKPT_DIR, "ude_alpha_self_repair_report.json")) or {}
    ece_pct = None
    if nli_rep.get("fused_val_verify"):
        ece_pct = float(nli_rep["fused_val_verify"].get("ece_pct", 99.0))
    elif nli_rep.get("base_val_verify"):
        ece_pct = float(nli_rep["base_val_verify"].get("ece_pct", 99.0))
    sr_pct = float(sr_rep.get("self_repair_pct", 0.0)) if sr_rep else None

    # Evaluate Proposal 27 Four-Gate Privilege Ladder
    gate2_checks = {
        "humaneval_ge_90": {"current": humaneval, "target": 90.0, "passed": humaneval >= 90.0, "gap": round(max(0.0, 90.0 - humaneval), 2)},
        "ifeval_ge_85": {"current": ifeval, "target": 85.0, "passed": ifeval >= 85.0, "gap": round(max(0.0, 85.0 - ifeval), 2)},
        "gsm8k_ge_60": {"current": gsm8k, "target": 60.0, "passed": gsm8k >= 60.0, "gap": round(max(0.0, 60.0 - gsm8k), 2)},
        "math500_ge_40": {"current": math500, "target": 40.0, "passed": math500 >= 40.0, "gap": round(max(0.0, 40.0 - math500), 2)},
        "arc_c_ge_70": {"current": arc_c, "target": 70.0, "passed": arc_c >= 70.0, "gap": round(max(0.0, 70.0 - arc_c), 2)},
        "mmlu_pro_ge_45": {"current": mmlu_pro, "target": 45.0, "passed": mmlu_pro >= 45.0, "gap": round(max(0.0, 45.0 - mmlu_pro), 2)},
        "ece_lt_10": {"current": ece_pct, "target": 10.0, "passed": (ece_pct is not None and ece_pct < 10.0), "gap": round(max(0.0, (ece_pct or 10.0) - 10.0), 2)},
    }
    gate2_passed = all(c["passed"] for c in gate2_checks.values())

    gate3_checks = {
        "aa_index_ge_75": {"current": aa_idx, "target": 75.0, "passed": aa_idx >= 75.0, "gap": round(max(0.0, 75.0 - aa_idx), 2)},
        "gsm8k_ge_85": {"current": gsm8k, "target": 85.0, "passed": gsm8k >= 85.0, "gap": round(max(0.0, 85.0 - gsm8k), 2)},
        "math500_ge_70": {"current": math500, "target": 70.0, "passed": math500 >= 70.0, "gap": round(max(0.0, 70.0 - math500), 2)},
        "arc_c_ge_85": {"current": arc_c, "target": 85.0, "passed": arc_c >= 85.0, "gap": round(max(0.0, 85.0 - arc_c), 2)},
        "mmlu_pro_ge_65": {"current": mmlu_pro, "target": 65.0, "passed": mmlu_pro >= 65.0, "gap": round(max(0.0, 65.0 - mmlu_pro), 2)},
        "self_repair_ge_50": {"current": sr_pct, "target": 50.0, "passed": (sr_pct is not None and sr_pct >= 50.0), "gap": round(max(0.0, 50.0 - (sr_pct or 0.0)), 2)},
    }
    gate3_passed = gate2_passed and all(c["passed"] for c in gate3_checks.values())

    active_gate = "GATE_3" if gate3_passed else ("GATE_2" if gate2_passed else "GATE_1")

    # Four-Axis Intrinsic Compass Frontier Prioritization
    # Priority = Headroom * Oracle_Verifiability * AA_Pillar_Leverage
    frontiers = [
        {
            "domain": "GSM8K_MultiStep_PoT",
            "current_pct": gsm8k,
            "gate2_target_pct": 60.0,
            "headroom_pct": round(100.0 - gsm8k, 1),
            "oracle_verifiability": 1.00,  # Exact rational Python execution
            "aa_leverage": 0.33,           # 1/3 of Pillar 4
            "recommended_engine": "UseQ-DeltaPoT (Zero-Transformer Slot-Pointer Gated-Conv/Delta-RNN + Multi-Gen Self-STaR)",
        },
        {
            "domain": "MATH500_Symbolic_CAS_PoT",
            "current_pct": math500,
            "gate2_target_pct": 40.0,
            "headroom_pct": round(100.0 - math500, 1),
            "oracle_verifiability": 0.95,  # SymPy + Z3 exact verification
            "aa_leverage": 0.33,
            "recommended_engine": "O2-CompMath v5 + Symbolic DeltaPoT + SymPy/Z3 Self-STaR",
        },
        {
            "domain": "MMLU_Pro_Academic_Reasoning",
            "current_pct": mmlu_pro,
            "gate2_target_pct": 45.0,
            "headroom_pct": round(100.0 - mmlu_pro, 1),
            "oracle_verifiability": 0.70,  # Disjoint textbook / STEM MCQ entailment
            "aa_leverage": 1.00,           # Full Pillar 1 (25% of Official AA!)
            "recommended_engine": "Atlas-800B Orthogonal Scientific Concept Graph + SpineCore-52B TQ-LOMO-STE",
        },
        {
            "domain": "ARC_Challenge_Science_Causality",
            "current_pct": arc_c,
            "gate2_target_pct": 70.0,
            "headroom_pct": round(100.0 - arc_c, 1),
            "oracle_verifiability": 0.78,  # Disjoint SciQ/OBQA/QASC entailment
            "aa_leverage": 1.00,           # Full Pillar 2 (25% of Official AA!)
            "recommended_engine": "SpineCore-52B Causal Science Fine-Tuning + Hypersphere Bilinear Verifier",
        },
        {
            "domain": "IFEval_Constraint_Fidelity",
            "current_pct": ifeval,
            "gate2_target_pct": 85.0,
            "headroom_pct": round(100.0 - ifeval, 1),
            "oracle_verifiability": 1.00,
            "aa_leverage": 0.33,
            "recommended_engine": "CSAT-O2 v4 + Multilingual Verified Templates (honest non-English support)",
        },
    ]
    for f in frontiers:
        f["compass_priority_score"] = round(f["headroom_pct"] * f["oracle_verifiability"] * f["aa_leverage"], 2)
    frontiers.sort(key=lambda x: x["compass_priority_score"], reverse=True)

    spine_summary = {
        "report_file": os.path.basename(spine_path) if spine_path else None,
        "total_params_b": spine_data.get("spine_total_params_b"),
        "peak_vram_mb": spine_data.get("peak_vram_mb"),
        "under_4gb_vram": spine_data.get("under_4gb_vram"),
        "tq_lomo_steps": spine_data.get("tq_lomo_steps"),
        "tq_lomo_ce_start": spine_data.get("tq_lomo_ce_start"),
        "tq_lomo_ce_end": spine_data.get("tq_lomo_ce_end"),
        "tq_lomo_ce_drop": spine_data.get("tq_lomo_ce_drop"),
        "tq_lomo_trits_flipped": spine_data.get("tq_lomo_total_trits_flipped"),
        "rlvr_heldout_acc_pct": spine_data.get("rlvr_heldout_acc_pct"),
        "veci_60_pct": spine_data.get("veci_60_pct"),
        "probe_garble_count": spine_data.get("probe_garble_count"),
    }

    state = {
        "schema": "ude_alpha_rsi_self_model_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "release_name": "Ude Alpha (954.53B)",
        "charter": "Proposal 27 — 100% Zero Transformer, Zero Softmax Attention, Zero KV-Cache, Zero BPE, <4GB VRAM, Zero Forgetting, Zero Cheating",
        "hardware_guard": {
            "mode": hw["mode"],
            "allow_gpu_training": hw["allow_gpu_training"],
            "ac_connected": hw["battery"].get("ac_connected"),
            "charge_pct": hw["battery"].get("charge_pct"),
            "gpu_name": hw["gpu"].get("name"),
            "gpu_vram_free_mb": hw["gpu"].get("vram_free_mb"),
            "gpu_temp_c": hw["gpu"].get("temp_c"),
            "disk_free_gb": hw["disk"].get("free_gb"),
        },
        "champion_eval": {
            "file": champion_file,
            "aa_intelligence_index": aa_idx,
            "aa_frontier_420": aa_420,
            "pure_ll_index": pure_ll,
            "benchmarks": {
                "HumanEval": humaneval,
                "HigherMath-100": higher_math,
                "IFEval": ifeval,
                "ARC-Challenge": arc_c,
                "ARC-Challenge-LL": arc_ll,
                "GSM8K": gsm8k,
                "MATH-500": math500,
                "MMLU-Pro": mmlu_pro,
            },
        },
        "spinecore_52b": spine_summary,
        "deltapot_self_star": deltapot_data,
        "gates": {
            "active_gate": active_gate,
            "gate_0_introspection": "ACTIVE",
            "gate_1_verifiable_self_training": "ACTIVE",
            "gate_2_bootstrapping": {
                "unlocked": gate2_passed,
                "passed_count": sum(1 for c in gate2_checks.values() if c["passed"]),
                "total_count": len(gate2_checks),
                "checks": gate2_checks,
            },
            "gate_3_arch_evolution": {
                "unlocked": gate3_passed,
                "checks": gate3_checks,
            },
        },
        "proposal_acceptance_stats": {
            "total_evaluated_rounds": len(history),
            "promoted_rounds": promoted_cnt,
            "rolled_back_rounds": rolled_back_cnt,
            "par_pct": round(100.0 * promoted_cnt / max(1, len(history)), 1),
        },
        "intrinsic_compass_frontiers": frontiers,
        "eval_history": history,
    }

    os.makedirs(CKPT_DIR, exist_ok=True)
    with open(STATE_OUT, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aa-report", default=None)
    ap.add_argument("--spine-report", default=None)
    ap.add_argument("--deltapot-report", default=None)
    args = ap.parse_args()
    st = build_self_model(args.aa_report, args.spine_report, args.deltapot_report)
    print(f"=== Ude Alpha Executable Self-Model ({st['gates']['active_gate']}) ===")
    print(f"HW Guard   : {st['hardware_guard']['mode']} | AC={st['hardware_guard']['ac_connected']} ({st['hardware_guard']['charge_pct']}%) | GPU={st['hardware_guard']['gpu_vram_free_mb']} MiB free @ {st['hardware_guard']['gpu_temp_c']}C | Disk={st['hardware_guard']['disk_free_gb']} GB")
    ce = st["champion_eval"]
    print(f"Champion   : {ce['file']} | AA={ce['aa_intelligence_index']} | AA-420={ce['aa_frontier_420']} | Pure-LL={ce['pure_ll_index']}")
    print(f"Pillars    : HumanEval={ce['benchmarks']['HumanEval']}% | IFEval={ce['benchmarks']['IFEval']}% | GSM8K={ce['benchmarks']['GSM8K']}% | MATH-500={ce['benchmarks']['MATH-500']}% | ARC-C={ce['benchmarks']['ARC-Challenge']}% | MMLU-Pro={ce['benchmarks']['MMLU-Pro']}%")
    g2 = st["gates"]["gate_2_bootstrapping"]
    print(f"Gate 2     : {g2['passed_count']}/{g2['total_count']} criteria met (Unlocked={g2['unlocked']})")
    print("Top Intrinsic Compass Frontiers:")
    for i, fr in enumerate(st["intrinsic_compass_frontiers"][:3], 1):
        print(f"  #{i} {fr['domain']}: score={fr['compass_priority_score']} (cur={fr['current_pct']}% -> target={fr['gate2_target_pct']}%) | {fr['recommended_engine']}")
    print(f"Saved ledger -> {STATE_OUT}")
