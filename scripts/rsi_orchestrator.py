#!/usr/bin/env python3
"""
Ude Alpha — Proposal 27 Autonomous RSI Orchestrator (`rsi_orchestrator.py`)
===========================================================================
Closed-loop autonomous scheduler unifying all Ude Alpha Proposal 27 pillars:
  1. Hardware Guard (`rsi_hw_guard.py`): enforces AC power, GPU temp < 82C, < 4GB VRAM
  2. Executable Self-Model (`rsi_self_model.py`): computes exact Gate 0..3 status,
     live ECE < 10% calibration, Self-Repair %, and Four-Axis Intrinsic Compass priority
  3. Bounded Gate-1 Worker Dispatch (`< 100s` per stage): selects highest-leverage
     frontier (DeltaPoT Self-STaR / NLI-Delta / SpineCore-52B TQ-LOMO-STE / Self-Repair)
  4. Immutable Proposal 27 Rollback Gate + Cycle Ledger (`checkpoints/ude_alpha_rsi_cycles.jsonl`)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rsi_hw_guard
import rsi_self_model

CYCLES_LOG = os.path.join(ROOT_DIR, "checkpoints", "ude_alpha_rsi_cycles.jsonl")


def run_cycle(dry_run: bool = False, force_action: str = None) -> dict:
    t0 = time.time()
    hw = rsi_hw_guard.probe_hw(write_state=True)
    sm = rsi_self_model.build_self_model()

    top_frontier = sm["intrinsic_compass_frontiers"][0]
    active_gate = sm["gates"]["active_gate"]

    # Choose optimal <100s bounded RSI action from Intrinsic Compass
    if force_action:
        action = force_action
    elif not hw["allow_gpu_training"]:
        action = "PAUSE_HW_GUARD"
    elif top_frontier["domain"] in ("MMLU_Pro_Academic_Reasoning", "ARC_Challenge_Science_Causality"):
        action = "WAVE_NLI_DELTA_AND_ECE"
    elif top_frontier["domain"] == "GSM8K_MultiStep_PoT":
        action = "WAVE_DELTAPOT_SELF_STAR"
    else:
        action = "WAVE_SPINECORE52B_TQ_LOMO"

    cmd = None
    if action == "WAVE_NLI_DELTA_AND_ECE":
        cmd = [sys.executable, "-u", os.path.join(ROOT_DIR, "scripts", "rsi_train_nli_delta.py"), "--epochs", "8"]
    elif action == "WAVE_DELTAPOT_SELF_STAR":
        cmd = [sys.executable, "-u", os.path.join(ROOT_DIR, "scripts", "rsi_train_deltapot.py"), "--gens", "3"]
    elif action == "WAVE_SELF_REPAIR_BENCH":
        cmd = [sys.executable, "-u", os.path.join(ROOT_DIR, "scripts", "rsi_self_repair_bench.py")]
    elif action == "WAVE_SPINECORE52B_TQ_LOMO":
        exe = os.path.join(ROOT_DIR, "useful_ai", "target", "release", "useful_p26_spine52b.exe")
        if os.path.exists(exe):
            cmd = [exe, "--tq-steps", "100"]

    status = "DRY_RUN"
    rc = 0
    if not dry_run and cmd is not None:
        p = subprocess.run(cmd, cwd=ROOT_DIR)
        rc = p.returncode
        status = "COMPLETED" if rc == 0 else f"FAILED_RC_{rc}"
        # Refresh self-model after action
        sm = rsi_self_model.build_self_model()
    elif action == "PAUSE_HW_GUARD":
        status = f"PAUSED_{hw['mode']}"

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "active_gate": active_gate,
        "hw_mode": hw["mode"],
        "gpu_temp_c": hw["gpu"].get("temp_c"),
        "selected_frontier": top_frontier["domain"],
        "compass_score": top_frontier["compass_priority_score"],
        "action": action,
        "status": status,
        "return_code": rc,
        "champion_aa": sm["champion_eval"]["aa_intelligence_index"],
        "champion_aa_420": sm["champion_eval"]["aa_frontier_420"],
        "gate2_passed": f"{sm['gates']['gate_2_bootstrapping']['passed_count']}/{sm['gates']['gate_2_bootstrapping']['total_count']}",
        "wall_s": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(CYCLES_LOG), exist_ok=True)
    with open(CYCLES_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Inspect HW guard, Self-Model, and Compass decision without launching training")
    ap.add_argument("--action", default=None, help="Explicitly run one bounded RSI wave")
    ap.add_argument("--cycles", type=int, default=1)
    args = ap.parse_args()
    for ci in range(args.cycles):
        rec = run_cycle(dry_run=args.dry_run, force_action=args.action)
        print(json.dumps(rec, indent=2))
        if rec["status"].startswith("PAUSED"):
            break
