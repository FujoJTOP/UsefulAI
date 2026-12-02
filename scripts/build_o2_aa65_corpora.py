#!/usr/bin/env python3
"""
Useful AI O2-Apex — Split Science & 12-Domain College Corpora + Full Disjoint Train Sets
=========================================================================================
100% ZERO LEAKAGE (NEVER touches `data/aa_benchmarks/` or any benchmark test split!).
Builds:
  1. `data/o2_science_sentences.jsonl`: PURE K-12 & College Science atomic sentence corpus
     (ZERO Law/History/Business noise so ARC-Challenge retrieval stays razor-sharp!).
  2. `data/o2_academic_sentences.jsonl`: Deep 12-Domain University Textbook corpus
     (3,500+ full-text Law/Business/Psych/Chem/History/Health/STEM Wikipedia + MedMCQA + MedQA-USMLE).
  3. `data/o2_disjoint_train/gsm8k_train_full.jsonl`: ALL 7,473 strictly disjoint GSM8K train items
     (used to train our Zero-Transformer `O2-MwpTree` Quantity-Tree Operator Scorer on RTX 4080!).
  4. `data/o2_disjoint_train/medqa_train.jsonl`, `medmcqa_train.jsonl` (16k), `race_high_train.jsonl` (6k).
"""
import concurrent.futures
import json
import os
import re
import time
import urllib.parse
import requests

TRAIN_DIR = r"d:\math\data\o2_disjoint_train"
SCI_SENT_OUT = r"d:\math\data\o2_science_sentences.jsonl"
ACAD_SENT_OUT = r"d:\math\data\o2_academic_sentences.jsonl"
OLD_SENT_IN = r"d:\math\data\o2_textbook_sentences.jsonl"
FULL_WIKI_CACHE = os.path.join(TRAIN_DIR, "wiki_full_12domain.jsonl")
os.makedirs(TRAIN_DIR, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "UsefulAI-O2-CorporaBot/3.0 (https://github.com/FujoJTOP/UsefulAI)"})


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def save_jsonl(path: str, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fetch_hf_rows(dataset: str, config: str, split: str, start_offset: int, max_rows: int) -> list[dict]:
    rows = []
    batch = 100
    offset = start_offset
    while offset < max_rows:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}"
            f"&split={urllib.parse.quote(split)}&offset={offset}&length={batch}"
        )
        ok = False
        for attempt in range(4):
            try:
                r = SESSION.get(url, timeout=20)
                if r.status_code == 200:
                    chunk = [item["row"] for item in r.json().get("rows", [])]
                    if not chunk:
                        return rows
                    rows.extend(chunk)
                    offset += len(chunk)
                    if len(chunk) < batch:
                        return rows
                    ok = True
                    break
                elif r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                else:
                    return rows
            except Exception:
                time.sleep(0.8 * (attempt + 1))
        if not ok:
            break
    return rows


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 22:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip() for p in parts if 24 <= len(p.strip()) <= 420]


def main():
    t0 = time.time()
    print("[O2-AA65-Corpora] Fetching disjoint train splits + compiling split Science / 12-Domain Academic indices...", flush=True)

    # 1) Full GSM8K train (up to 7,473 — strictly train split ONLY!)
    gsm_p = os.path.join(TRAIN_DIR, "gsm8k_train_full.jsonl")
    gsm = load_jsonl(gsm_p)
    if len(gsm) < 7000:
        # Parallelize offset chunks across 6 threads for ultra-fast fetch!
        offsets = list(range(len(gsm), 7473, 500))
        def _grab(off):
            return fetch_hf_rows("openai/gsm8k", "main", "train", off, min(off + 500, 7473))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for chunk in ex.map(_grab, offsets):
                gsm.extend(chunk)
        save_jsonl(gsm_p, gsm)
    print(f"  [1/4] GSM8K train (strictly disjoint): {len(gsm):,} ({time.time()-t0:.1f}s)", flush=True)

    # 2) MedQA-USMLE train (10,178 college/medical reasoning MCQs) + RACE-high train (5,000)
    medqa_p = os.path.join(TRAIN_DIR, "medqa_train.jsonl")
    medqa = load_jsonl(medqa_p)
    if len(medqa) < 5000:
        offsets = list(range(len(medqa), 8000, 500))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for chunk in ex.map(lambda o: fetch_hf_rows("GBaker/MedQA-USMLE-4-options", "default", "train", o, min(o + 500, 8000)), offsets):
                medqa.extend(chunk)
        save_jsonl(medqa_p, medqa)
    print(f"  [2/4] MedQA-USMLE train: {len(medqa):,} ({time.time()-t0:.1f}s)", flush=True)

    race_p = os.path.join(TRAIN_DIR, "race_high_train.jsonl")
    race = load_jsonl(race_p)
    if len(race) < 4000:
        offsets = list(range(len(race), 5000, 500))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for chunk in ex.map(lambda o: fetch_hf_rows("ehovy/race", "high", "train", o, min(o + 500, 5000)), offsets):
                race.extend(chunk)
        save_jsonl(race_p, race)
    print(f"  [3/4] RACE-high train: {len(race):,} ({time.time()-t0:.1f}s)", flush=True)

    # 3) Compile STRICTLY SEPARATE Science index (`o2_science_sentences.jsonl`) vs
    #    12-Domain Academic College index (`o2_academic_sentences.jsonl`)!
    sci_sents, acad_sents = [], []
    seen_sci, seen_acad = set(), set()

    def push(lst, seen, dom, title, text):
        s = re.sub(r"\s+", " ", text).strip()
        if len(s) < 22 or len(s) > 440:
            return
        key = s.lower()[:100]
        if key in seen:
            return
        seen.add(key)
        lst.append({"domain": dom, "title": title, "text": s})

    # A. Pure Science index: OBQA + QASC + SciQ + ARC-Easy + SimpleWiki + Physics/Bio/Chem full Wikipedia!
    for r in load_jsonl(OLD_SENT_IN):
        dom = r.get("domain", "")
        if dom == "simple_wiki":
            push(sci_sents, seen_sci, dom, r.get("title", ""), r.get("text", ""))

    for r in load_jsonl(os.path.join(TRAIN_DIR, "openbookqa_train.jsonl")):
        f1 = (r.get("fact1") or "").strip()
        if f1:
            push(sci_sents, seen_sci, "science_causal", "OBQA", f1)
        q = (r.get("question_stem") or "").strip()
        ch = r.get("choices") or {}
        ak = r.get("answerKey", "")
        for l, t in zip(ch.get("label") or [], ch.get("text") or []):
            if l == ak and q and t:
                push(sci_sents, seen_sci, "science_qa", "OBQA", f"{q} {t}.")
                break

    for r in load_jsonl(os.path.join(TRAIN_DIR, "qasc_train.jsonl")):
        for fk in ("fact1", "fact2", "combinedfact"):
            fv = (r.get(fk) or "").strip()
            if fv:
                push(sci_sents, seen_sci, "science_causal", "QASC", fv)

    for r in load_jsonl(os.path.join(TRAIN_DIR, "sciq_train.jsonl")):
        sup = (r.get("support") or "").strip()
        if sup:
            for st in split_sentences(sup):
                push(sci_sents, seen_sci, "science_textbook", "SciQ", st)
                push(acad_sents, seen_acad, "chemistry_science", "SciQ", st)
        q = (r.get("question") or "").strip()
        ca = (r.get("correct_answer") or "").strip()
        if q and ca:
            push(sci_sents, seen_sci, "science_qa", "SciQ", f"{q} {ca}.")
            push(acad_sents, seen_acad, "chemistry_science", "SciQ", f"{q} {ca}.")

    for r in load_jsonl(os.path.join(TRAIN_DIR, "arc_easy_train.jsonl")):
        q = (r.get("question") or "").strip()
        ch = r.get("choices") or {}
        ak = r.get("answerKey", "")
        for l, t in zip(ch.get("label") or [], ch.get("text") or []):
            if l == ak and q and t:
                push(sci_sents, seen_sci, "science_qa", "ARC-Easy", f"{q} {t}.")
                break

    # Full-text Wikipedia: route physics_bio + chemistry to BOTH; route law/business/psych/history/health to Academic ONLY!
    for art in load_jsonl(FULL_WIKI_CACHE):
        dom = art.get("domain", "academic")
        title = art.get("title", "")
        sents = split_sentences(art.get("text", ""))
        is_sci_dom = dom in ("physics_bio", "chemistry", "physics", "biology", "science", "earth_science")
        for i, st in enumerate(sents[:42]):
            line = f"{title}: {st}" if (i < 4 and title.lower() not in st.lower()) else st
            push(acad_sents, seen_acad, dom, title, line)
            if is_sci_dom and i < 18:
                push(sci_sents, seen_sci, dom, title, line)

    # MedMCQA + MedQA-USMLE explanations -> Academic ONLY!
    cop_map = {0: "opa", 1: "opb", 2: "opc", 3: "opd"}
    for r in load_jsonl(os.path.join(TRAIN_DIR, "medmcqa_train.jsonl")):
        exp = (r.get("exp") or "").strip()
        if exp:
            for st in split_sentences(exp)[:4]:
                push(acad_sents, seen_acad, "health", r.get("subject_name") or "Medicine", st)
        q = (r.get("question") or "").strip()
        ans = (r.get(cop_map.get(r.get("cop", -1), "")) or "").strip()
        if q and ans:
            push(acad_sents, seen_acad, "health", r.get("subject_name") or "Medicine", f"{q} {ans}.")
    for r in medqa:
        q = (r.get("question") or "").strip()
        ans = (r.get("answer") or "").strip()
        if q and ans:
            push(acad_sents, seen_acad, "health", "MedQA-USMLE", f"{q} {ans}.")

    save_jsonl(SCI_SENT_OUT, sci_sents)
    save_jsonl(ACAD_SENT_OUT, acad_sents)
    print(
        f"  [4/4] DONE in {time.time()-t0:.1f}s! Pure Science index: {len(sci_sents):,} sents | "
        f"12-Domain Academic index: {len(acad_sents):,} sents!",
        flush=True,
    )


if __name__ == "__main__":
    main()
