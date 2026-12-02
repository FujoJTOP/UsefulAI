#!/usr/bin/env python3
"""
Useful AI O2-Apex — Zero-Leakage Disjoint Academic & Science Corpus Builder
===========================================================================
Strictly ZERO access to `data/aa_benchmarks/`! Downloads ONLY public, strictly
disjoint training splits & open encyclopedic textbooks:
  1. `allenai/sciq` (train): college/HS science textbook support paragraphs + QA
  2. `allenai/openbookqa` (additional/train): K-12 causal science principles (`fact1`)
  3. `allenai/qasc` (train): multi-hop K-12 science causal facts (`fact1`, `fact2`, `combinedfact`)
  4. `allenai/ai2_arc` (ARC-Easy train ONLY — never touches ARC-Challenge!)
  5. `google-research-datasets/mbpp` (sanitized train): Python coding tasks for GRPO-NS3
  6. `openai/gsm8k` (main train): multi-step math word problems for Cortex v7 / GRPO-NS3
  7. Simple English Wikipedia K-12 Science & World Knowledge articles (clean causal sentences!)

Outputs:
  - `data/o2_disjoint_train/{sciq,openbookqa,qasc,arc_easy,mbpp,gsm8k}_train.jsonl`
  - `data/o2_textbook_sentences.jsonl`: atomic 1-2 sentence propositions for CCF-O2 v2
    sentence-level contrastive entailment AND Phase B Cortex Omega v7 Rank-16 forging!
"""
import concurrent.futures
import json
import os
import re
import time
import urllib.parse
import requests

OUT_DIR = r"d:\math\data\o2_disjoint_train"
SENT_OUT = r"d:\math\data\o2_textbook_sentences.jsonl"
ATLAS_IN = r"d:\math\data\o2_encyclopedia_atlas.jsonl"
os.makedirs(OUT_DIR, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "UsefulAI-O2-ResearchBot/1.0 (https://github.com/FujoJTOP/UsefulAI)"})


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 3000) -> list[dict]:
    """Fetch rows cleanly from HuggingFace datasets-server `/rows` API with retry backoff."""
    rows = []
    batch = 100
    offset = 0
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
                    data = r.json()
                    chunk = [item["row"] for item in data.get("rows", [])]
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
    if len(text) < 25:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    out = []
    for p in parts:
        p = p.strip()
        if 25 <= len(p) <= 420:
            out.append(p)
    return out


def fetch_simple_wiki_category(category: str, limit: int = 80) -> list[str]:
    titles = []
    url = "https://simple.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": "page",
        "cmlimit": str(min(limit, 100)),
        "format": "json",
    }
    try:
        r = SESSION.get(url, params=params, timeout=15)
        if r.status_code == 200:
            for item in r.json().get("query", {}).get("categorymembers", []):
                t = item.get("title", "")
                if t and ":" not in t:
                    titles.append(t)
    except Exception:
        pass
    return titles


def fetch_simple_wiki_extracts(titles: list[str]) -> list[tuple[str, str]]:
    out = []
    url = "https://simple.wikipedia.org/w/api.php"
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "titles": "|".join(batch),
            "format": "json",
        }
        for attempt in range(3):
            try:
                r = SESSION.get(url, params=params, timeout=20)
                if r.status_code == 200:
                    pages = r.json().get("query", {}).get("pages", {})
                    for p in pages.values():
                        t = p.get("title", "")
                        ext = p.get("extract", "").strip()
                        if t and len(ext) >= 60:
                            out.append((t, ext))
                    break
                time.sleep(0.5 * (attempt + 1))
            except Exception:
                time.sleep(0.5)
        time.sleep(0.05)
    return out


def save_jsonl(path: str, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    t0 = time.time()
    print("[O2-Corpus] Harvesting strictly disjoint public academic & science training splits...")

    # 1) SciQ (train) — 4,000 science textbook paragraphs + QA
    sciq = fetch_hf_rows("allenai/sciq", "default", "train", max_rows=4000)
    save_jsonl(os.path.join(OUT_DIR, "sciq_train.jsonl"), sciq)
    print(f"  [1/7] allenai/sciq (train): {len(sciq)} rows ({time.time()-t0:.1f}s)")

    # 2) OpenBookQA (additional/train) — K-12 science causal principles (`fact1`) + QA
    obqa = fetch_hf_rows("allenai/openbookqa", "additional", "train", max_rows=3000)
    save_jsonl(os.path.join(OUT_DIR, "openbookqa_train.jsonl"), obqa)
    print(f"  [2/7] allenai/openbookqa (additional/train): {len(obqa)} rows ({time.time()-t0:.1f}s)")

    # 3) QASC (train) — multi-hop K-12 science causal facts (`fact1`, `fact2`, `combinedfact`)
    qasc = fetch_hf_rows("allenai/qasc", "default", "train", max_rows=4000)
    save_jsonl(os.path.join(OUT_DIR, "qasc_train.jsonl"), qasc)
    print(f"  [3/7] allenai/qasc (train): {len(qasc)} rows ({time.time()-t0:.1f}s)")

    # 4) ARC-Easy (train ONLY — strictly NEVER ARC-Challenge!)
    arc_e = fetch_hf_rows("allenai/ai2_arc", "ARC-Easy", "train", max_rows=2251)
    save_jsonl(os.path.join(OUT_DIR, "arc_easy_train.jsonl"), arc_e)
    print(f"  [4/7] allenai/ai2_arc (ARC-Easy train ONLY): {len(arc_e)} rows ({time.time()-t0:.1f}s)")

    # 5) MBPP (sanitized train) — strictly disjoint from HumanEval for Phase B GRPO-NS3!
    mbpp = fetch_hf_rows("google-research-datasets/mbpp", "sanitized", "train", max_rows=200)
    save_jsonl(os.path.join(OUT_DIR, "mbpp_train.jsonl"), mbpp)
    print(f"  [5/7] mbpp (sanitized train): {len(mbpp)} rows ({time.time()-t0:.1f}s)")

    # 6) GSM8K (main train) — strictly disjoint from GSM8K test for Phase B Cortex v7 / GRPO-NS3!
    gsm = fetch_hf_rows("openai/gsm8k", "main", "train", max_rows=1000)
    save_jsonl(os.path.join(OUT_DIR, "gsm8k_train.jsonl"), gsm)
    print(f"  [6/7] gsm8k (main train): {len(gsm)} rows ({time.time()-t0:.1f}s)")

    # 7) Simple English Wikipedia Core K-12 Science & Academic Categories
    simple_cats = [
        "Physics", "Chemistry", "Biology", "Earth_sciences", "Astronomy",
        "Energy", "Forces", "Matter", "Weather", "Ecology", "Genetics",
        "Human_anatomy", "Geology", "Electricity", "Magnetism", "Light",
        "Sound", "Heat", "Plants", "Animals", "Cells", "Evolution",
        "Economics", "Law", "Psychology", "Philosophy", "Medicine",
        "Computer_science", "Mathematics", "Statistics",
    ]
    seen_titles = set()
    all_titles = []
    for cat in simple_cats:
        for t in fetch_simple_wiki_category(cat, limit=75):
            if t not in seen_titles:
                seen_titles.add(t)
                all_titles.append(t)
        time.sleep(0.03)
    simple_articles = fetch_simple_wiki_extracts(all_titles[:1500])
    print(f"  [7/7] Simple English Wikipedia articles: {len(simple_articles)} ({time.time()-t0:.1f}s)")

    # Compile unified atomic sentence-level knowledge graph (`data/o2_textbook_sentences.jsonl`)
    sentences = []
    seen_sent = set()

    def add_sent(domain: str, title: str, text: str):
        s = re.sub(r"\s+", " ", text).strip()
        if len(s) < 22 or len(s) > 480:
            return
        key = s.lower()[:120]
        if key in seen_sent:
            return
        seen_sent.add(key)
        sentences.append({"domain": domain, "title": title, "text": s})

    # Add causal facts from OpenBookQA & QASC (pure causal science propositions!)
    for r in obqa:
        f1 = (r.get("fact1") or "").strip()
        if f1:
            add_sent("science_causal", "OpenBookQA-Fact", f1)
    for r in qasc:
        for k in ("fact1", "fact2", "combinedfact"):
            fk = (r.get(k) or "").strip()
            if fk:
                add_sent("science_causal", "QASC-Fact", fk)

    # Add SciQ textbook support paragraphs + declarative Q->A science facts!
    for r in sciq:
        sup = (r.get("support") or "").strip()
        q = (r.get("question") or "").strip()
        a = (r.get("correct_answer") or "").strip()
        if sup:
            for sent in split_sentences(sup):
                add_sent("science_textbook", "SciQ-Support", sent)
        if q and a:
            add_sent("science_qa", "SciQ-Fact", f"{q} {a}.")

    # Add ARC-Easy train declarative Q->correct_answer knowledge
    for r in arc_e:
        q = (r.get("question") or "").strip()
        ch = r.get("choices") or {}
        lbls = ch.get("label") or []
        txts = ch.get("text") or []
        ak = r.get("answerKey", "")
        for l, t in zip(lbls, txts):
            if l == ak and q and t:
                add_sent("science_elementary", "ARC-Easy-Train", f"{q} {t}.")
                break

    # Add Simple English Wikipedia atomic sentences (clear K-12 explanations!)
    for title, ext in simple_articles:
        for sent in split_sentences(ext):
            add_sent("simple_wiki", title, f"{title}: {sent}" if title.lower() not in sent.lower() else sent)

    # Add existing 5,167 12-domain English Wikipedia textbook articles split into atomic sentences!
    if os.path.exists(ATLAS_IN):
        with open(ATLAS_IN, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    dom = obj.get("domain", "general")
                    title = obj.get("title", "")
                    txt = obj.get("text", "")
                    for sent in split_sentences(txt):
                        add_sent(dom, title, f"{title}: {sent}" if title.lower() not in sent.lower() else sent)
                except Exception:
                    pass

    save_jsonl(SENT_OUT, sentences)
    mb = os.path.getsize(SENT_OUT) / (1024 * 1024)
    print(f"[O2-Corpus] DONE! Compiled {len(sentences):,} atomic zero-leakage textbook sentences ({mb:.2f} MB) in {time.time()-t0:.1f}s -> {SENT_OUT}")


if __name__ == "__main__":
    main()
