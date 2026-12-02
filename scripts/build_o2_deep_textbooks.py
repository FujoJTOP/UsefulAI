#!/usr/bin/env python3
"""
Useful AI O2-Apex — Full-Text 12-Domain University Textbook & Disjoint Academic Harvester
==========================================================================================
100% ZERO LEAKAGE (NEVER touches `data/aa_benchmarks/` or any benchmark test split!).
Uses MediaWiki `prop=revisions&rvprop=content` (50 FULL articles per HTTP request!) plus
strictly disjoint public training splits (`SciQ-train`, `QASC-train`, `OpenBookQA-train`,
`ARC-Easy-train`, `MedMCQA-train`, `LexGLUE/CaseHOLD-train`, `CommonsenseQA-train`) to
compile a massive 300k+ atomic textbook sentence atlas (`data/o2_textbook_sentences.jsonl`)
and disjoint multi-domain training sets for our Non-Transformer Holographic Dual-Encoders.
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
FULL_WIKI_CACHE = os.path.join(OUT_DIR, "wiki_full_12domain.jsonl")
os.makedirs(OUT_DIR, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "UsefulAI-O2-AcademicBot/2.0 (https://github.com/FujoJTOP/UsefulAI)"})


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


def clean_wikitext(raw: str) -> str:
    """Fast, pure-regex MediaWiki wikitext -> clean academic prose converter."""
    # Cut off References / External links / See also tail
    s = re.split(r"\n==\s*(?:References|External links|See also|Further reading|Notes|Bibliography)\s*==", raw, maxsplit=1, flags=re.I)[0]
    # Remove HTML comments & ref tags
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<ref[^/]*/>", " ", s, flags=re.I)
    s = re.sub(r"<math[^>]*>(.*?)</math>", r" \1 ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    # Remove tables {| ... |}
    s = re.sub(r"\{\|.*?\|\}", " ", s, flags=re.S)
    # Remove nested templates {{ ... }} (3 passes cleanly strip infoboxes & citations)
    for _ in range(3):
        s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    # Remove File/Image/Category links
    s = re.sub(r"\[\[(?:File|Image|Category|Media):[^\]]+\]\]", " ", s, flags=re.I)
    # Convert [[Target|Display]] -> Display and [[Target]] -> Target
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # Remove external URLs [http... label] -> label
    s = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", " ", s)
    # Strip bold/italic/headings markup
    s = re.sub(r"'''?", "", s)
    s = re.sub(r"==+[^=]+==+", "\n", s)
    s = re.sub(r"^\s*[*#:;|!].*$", " ", s, flags=re.M)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 22:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip() for p in parts if 24 <= len(p.strip()) <= 420]


def fetch_wiki_cat_titles(cat: str, limit: int = 80) -> list[str]:
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{cat}",
        "cmtype": "page",
        "cmlimit": str(min(limit, 100)),
        "format": "json",
    }
    try:
        r = SESSION.get(url, params=params, timeout=15)
        if r.status_code == 200:
            return [m["title"] for m in r.json().get("query", {}).get("categorymembers", []) if ":" not in m.get("title", "")]
    except Exception:
        pass
    return []


def fetch_wiki_revisions_batch(titles: list[str]) -> list[tuple[str, str]]:
    """Fetch up to 50 FULL Wikipedia articles per HTTP call via prop=revisions!"""
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "redirects": "1",
        "titles": "|".join(titles[:50]),
        "format": "json",
    }
    for attempt in range(4):
        try:
            r = SESSION.get(url, params=params, timeout=30)
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                out = []
                for p in pages.values():
                    t = p.get("title", "")
                    revs = p.get("revisions", [])
                    if t and revs:
                        raw = revs[0].get("slots", {}).get("main", {}).get("*", "")
                        if raw and not raw.lstrip().upper().startswith("#REDIRECT"):
                            cleaned = clean_wikitext(raw)
                            if len(cleaned) >= 200:
                                out.append((t, cleaned[:14000]))
                return out
            elif r.status_code in (429, 503):
                time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return []


def main():
    t0 = time.time()
    print("[O2-DeepTextbooks v2] Building 300k+ 12-Domain University Textbook Atlas + Disjoint Academic Splits...", flush=True)

    # 1) Fetch strictly disjoint public academic MCQ train splits (ZERO benchmark overlap!)
    med_p = os.path.join(OUT_DIR, "medmcqa_train.jsonl")
    med = load_jsonl(med_p)
    if len(med) < 8000:
        med = fetch_hf_rows("openlifescienceai/medmcqa", "default", "train", len(med), 8000) if not med else med + fetch_hf_rows("openlifescienceai/medmcqa", "default", "train", len(med), 8000)
        save_jsonl(med_p, med)
    print(f"  [1/5] MedMCQA train: {len(med)} ({time.time()-t0:.1f}s)", flush=True)

    csqa_p = os.path.join(OUT_DIR, "commonsense_qa_train.jsonl")
    csqa = load_jsonl(csqa_p)
    if len(csqa) < 5000:
        csqa.extend(fetch_hf_rows("tau/commonsense_qa", "default", "train", len(csqa), 5000))
        save_jsonl(csqa_p, csqa)
    print(f"  [2/5] CommonsenseQA train: {len(csqa)} ({time.time()-t0:.1f}s)", flush=True)

    case_p = os.path.join(OUT_DIR, "casehold_train.jsonl")
    casehold = load_jsonl(case_p)
    if len(casehold) < 3000:
        casehold.extend(fetch_hf_rows("coastalcph/lex_glue", "case_hold", "train", len(casehold), 3000))
        save_jsonl(case_p, casehold)
    print(f"  [3/5] LexGLUE CaseHOLD (Law) train: {len(casehold)} ({time.time()-t0:.1f}s)", flush=True)

    # 2) Fetch 2,500+ FULL-TEXT university Wikipedia articles via prop=revisions (50/call!)
    full_wiki = load_jsonl(FULL_WIKI_CACHE)
    if len(full_wiki) < 2200:
        cats_by_domain = {
            "law": [
                "Contract_law", "Tort_law", "Criminal_law", "Constitutional_law", "Property_law",
                "Civil_procedure", "Evidence_law", "Administrative_law", "Corporate_law", "Intellectual_property_law",
                "Jurisprudence", "Legal_doctrines_and_principles", "United_States_constitutional_law",
            ],
            "business": [
                "Corporate_finance", "Financial_accounting", "Managerial_accounting", "Microeconomics",
                "Macroeconomics", "Marketing", "Operations_management", "Strategic_management",
                "Financial_ratios", "Investment", "Game_theory", "Organizational_behavior", "Supply_chain_management",
            ],
            "psychology": [
                "Cognitive_psychology", "Social_psychology", "Developmental_psychology", "Clinical_psychology",
                "Behavioral_neuroscience", "Personality_psychology", "Memory", "Psychological_theories",
                "Psychotherapy", "Mental_disorders", "Learning_theory_(education)", "Perception",
            ],
            "chemistry": [
                "Organic_chemistry", "Physical_chemistry", "Inorganic_chemistry", "Biochemistry",
                "Chemical_kinetics", "Chemical_thermodynamics", "Analytical_chemistry", "Acid-base_chemistry",
                "Electrochemistry", "Quantum_chemistry", "Functional_groups", "Chemical_reactions",
            ],
            "history": [
                "World_history", "Ancient_history", "Middle_Ages", "Early_modern_period", "Modern_history",
                "History_of_the_United_States", "History_of_Europe", "History_of_East_Asia", "Cold_War",
                "Industrial_Revolution", "World_War_I", "World_War_II", "Age_of_Enlightenment",
            ],
            "health": [
                "Internal_medicine", "Pharmacology", "Pathology", "Epidemiology", "Human_physiology",
                "Human_anatomy", "Immunology", "Nutrition", "Public_health", "Neurology",
                "Cardiology", "Endocrinology", "Infectious_diseases", "Genetics",
            ],
            "physics_bio": [
                "Classical_mechanics", "Electromagnetism", "Thermodynamics", "Quantum_mechanics", "Optics",
                "Cell_biology", "Molecular_biology", "Evolutionary_biology", "Ecology", "Earth_science",
                "Astronomy", "Plate_tectonics", "Weather", "Atmospheric_science",
            ],
        }
        seen_t = {r["title"] for r in full_wiki}
        todo_pairs: list[tuple[str, str]] = []
        for dom, cats in cats_by_domain.items():
            for cat in cats:
                for t in fetch_wiki_cat_titles(cat, limit=45):
                    if t not in seen_t:
                        seen_t.add(t)
                        todo_pairs.append((dom, t))
                time.sleep(0.01)

        if os.path.exists(ATLAS_IN):
            for r in load_jsonl(ATLAS_IN):
                t = r.get("title", "")
                d = r.get("domain", "general")
                if t and t not in seen_t:
                    seen_t.add(t)
                    todo_pairs.append((d, t))

        title_to_dom = {t: d for d, t in todo_pairs}
        titles_list = [t for _, t in todo_pairs[:3000]]
        batches = [titles_list[i : i + 40] for i in range(0, len(titles_list), 40)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_wiki_revisions_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                for title, txt in fut.result():
                    full_wiki.append({"domain": title_to_dom.get(title, "academic"), "title": title, "text": txt})
        save_jsonl(FULL_WIKI_CACHE, full_wiki)
    print(f"  [4/5] Full-text university Wikipedia articles cached: {len(full_wiki)} ({time.time()-t0:.1f}s)", flush=True)

    # 3) Compile unified atomic textbook sentence atlas (`data/o2_textbook_sentences.jsonl`)
    sentences = []
    seen_s = set()

    def add_sent(domain: str, title: str, text: str):
        s = re.sub(r"\s+", " ", text).strip()
        if len(s) < 22 or len(s) > 440:
            return
        key = s.lower()[:100]
        if key in seen_s:
            return
        seen_s.add(key)
        sentences.append({"domain": domain, "title": title, "text": s})

    # Keep SimpleWiki sentences
    for old in load_jsonl(SENT_OUT):
        if old.get("domain") == "simple_wiki":
            add_sent("simple_wiki", old.get("title", ""), old.get("text", ""))

    # Existing disjoint K-12 & College Science train splits
    for r in load_jsonl(os.path.join(OUT_DIR, "openbookqa_train.jsonl")):
        f1 = (r.get("fact1") or "").strip()
        if f1:
            add_sent("science_causal", "OpenBookQA-Fact", f1)
        q = (r.get("question_stem") or "").strip()
        ch = r.get("choices") or {}
        ak = r.get("answerKey", "")
        for l, t in zip(ch.get("label") or [], ch.get("text") or []):
            if l == ak and q and t:
                add_sent("science_causal", "OpenBookQA-QA", f"{q} {t}.")
                break

    for r in load_jsonl(os.path.join(OUT_DIR, "qasc_train.jsonl")):
        for fk in ("fact1", "fact2", "combinedfact"):
            fv = (r.get(fk) or "").strip()
            if fv:
                add_sent("science_causal", "QASC-Fact", fv)

    for r in load_jsonl(os.path.join(OUT_DIR, "sciq_train.jsonl")):
        sup = (r.get("support") or "").strip()
        if sup:
            for st in split_sentences(sup):
                add_sent("science_textbook", "SciQ-Support", st)
        q = (r.get("question") or "").strip()
        ca = (r.get("correct_answer") or "").strip()
        if q and ca:
            add_sent("science_textbook", "SciQ-QA", f"{q} {ca}.")

    for r in load_jsonl(os.path.join(OUT_DIR, "arc_easy_train.jsonl")):
        q = (r.get("question") or "").strip()
        ch = r.get("choices") or {}
        ak = r.get("answerKey", "")
        for l, t in zip(ch.get("label") or [], ch.get("text") or []):
            if l == ak and q and t:
                add_sent("science_qa", "ARC-Easy-Train", f"{q} {t}.")
                break

    # MedMCQA train textbook explanations (Health / Medicine / Biochemistry / Pharmacology)
    cop_map = {0: "opa", 1: "opb", 2: "opc", 3: "opd"}
    for r in med:
        exp = (r.get("exp") or "").strip()
        if exp:
            for st in split_sentences(exp)[:4]:
                add_sent("health_med", r.get("subject_name") or "Medicine", st)
        q = (r.get("question") or "").strip()
        ans = (r.get(cop_map.get(r.get("cop", -1), "")) or "").strip()
        if q and ans:
            add_sent("health_med", r.get("subject_name") or "Medicine", f"{q} {ans}.")

    # LexGLUE CaseHOLD train legal holdings (Law)
    for r in casehold:
        ctx = (r.get("context") or "").strip()
        endings = r.get("endings") or []
        lbl = r.get("label", -1)
        if 0 <= lbl < len(endings) and ctx:
            hold = endings[lbl].strip()
            add_sent("law", "CaseHOLD-Train", f"{ctx[-200:]} {hold}")

    # Full-text 12-domain University Wikipedia articles (up to 40 atomic sentences per article!)
    for art in full_wiki:
        dom = art.get("domain", "academic")
        title = art.get("title", "")
        sents = split_sentences(art.get("text", ""))
        for i, st in enumerate(sents[:42]):
            if i < 4 and title.lower() not in st.lower():
                add_sent(dom, title, f"{title}: {st}")
            else:
                add_sent(dom, title, st)

    save_jsonl(SENT_OUT, sentences)
    mb = os.path.getsize(SENT_OUT) / (1024 * 1024)
    print(f"  [5/5] DONE! Compiled {len(sentences):,} atomic university textbook sentences ({mb:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
