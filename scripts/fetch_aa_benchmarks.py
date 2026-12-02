#!/usr/bin/env python3
"""
Download REAL, VERBATIM, UNMODIFIED official test subsets from HuggingFace
mirroring the Artificial Analysis Intelligence Index 4-Pillar evaluation suite:
  1. Knowledge Work (25%): TIGER-Lab/MMLU-Pro (test split, 10-option A-J, 60 items)
  2. Science        (25%): allenai/ai2_arc ARC-Challenge (test split, 60 items)
  3. Coding         (25%): openai/openai_humaneval (test split, 50 real unit-tested tasks)
  4. General / Math / IF (25%):
     - HuggingFaceH4/MATH-500 (test split, 50 items)
     - openai/gsm8k (test split, 50 items)
     - google/IFEval (train split, 50 verifiable instruction-following items)
Total = 320 REAL third-party public benchmark items (ZERO self-written questions!).
"""
import json
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("d:/math/data/aa_benchmarks")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "UsefulAGI-AAII-Bench/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [x["row"] for x in data["rows"]]


def save_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows):3d} real rows -> {path}")


def main():
    # 1) MMLU-Pro (60 stratified across offsets so multiple disciplines are represented!)
    mmlu = []
    for off in [0, 1200, 2400, 3600, 4800, 6000]:
        mmlu.extend(fetch_rows("TIGER-Lab/MMLU-Pro", "default", "test", off, 10))
        time.sleep(0.2)
    save_jsonl(OUT_DIR / "mmlu_pro_60.jsonl", mmlu)

    # 2) ARC-Challenge (60 real science reasoning MCQs)
    arc = fetch_rows("allenai/ai2_arc", "ARC-Challenge", "test", 0, 60)
    save_jsonl(OUT_DIR / "arc_challenge_60.jsonl", arc)

    # 3) HumanEval (50 real Python programming tasks with real check() unit tests)
    he = fetch_rows("openai/openai_humaneval", "openai_humaneval", "test", 0, 50)
    save_jsonl(OUT_DIR / "humaneval_50.jsonl", he)

    # 4) MATH-500 (50 real competition math problems across levels 1-5)
    math500 = fetch_rows("HuggingFaceH4/MATH-500", "default", "test", 0, 50)
    save_jsonl(OUT_DIR / "math500_50.jsonl", math500)

    # 5) GSM8K (50 real multi-step grade-school math word problems)
    gsm8k = fetch_rows("openai/gsm8k", "main", "test", 0, 50)
    save_jsonl(OUT_DIR / "gsm8k_50.jsonl", gsm8k)

    # 6) IFEval (50 real verifiable instruction-following constraint tests)
    ifeval = fetch_rows("google/IFEval", "default", "train", 0, 50)
    save_jsonl(OUT_DIR / "ifeval_50.jsonl", ifeval)

    print("ALL 320 REAL THIRD-PARTY OFFICIAL BENCHMARK ITEMS READY!")


if __name__ == "__main__":
    main()
