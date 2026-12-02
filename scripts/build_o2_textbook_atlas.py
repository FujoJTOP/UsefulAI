#!/usr/bin/env python3
"""
Useful AI O2-Apex — Zero-Leakage Multi-Domain Encyclopedia & Science Textbook Atlas Builder
===========================================================================================
Streams authoritative English reference articles across all 14 academic & science domains
directly from official English Wikipedia API (`en.wikipedia.org/w/api.php`) using category
members & broad domain topic seeds.

STRICT ANTI-CHEATING FIREWALL:
- NEVER reads `data/aa_benchmarks/` or any benchmark file!
- Pure general encyclopedia & textbook knowledge (Physics, Chemistry, Biology, Earth Science,
  Astronomy, Computer Science, Mathematics, Statistics, Economics, Finance, Law, History,
  Philosophy, Psychology, Engineering, Medicine).
- Output: `data/o2_encyclopedia_atlas.jsonl` (powers both CCF-O2 BM25+Bigram retrieval AND
  Phase B Rank-16 Tier-2 300B Atlas crystallization!).
"""
import concurrent.futures
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

OUT_PATH = pathlib.Path("d:/math/data/o2_encyclopedia_atlas.jsonl")
UA = "UsefulAI-O2-TextbookAtlas/1.0 (https://github.com/FujoJTOP/UsefulAI; research)"

# 100% general standard Wikipedia encyclopedic categories covering school/college textbooks across all fields!
WIKI_CATEGORIES = [
    ("physics", "Category:Classical_mechanics"),
    ("physics", "Category:Thermodynamics"),
    ("physics", "Category:Electromagnetism"),
    ("physics", "Category:Optics"),
    ("physics", "Category:Quantum_mechanics"),
    ("physics", "Category:Nuclear_physics"),
    ("physics", "Category:Waves"),
    ("physics", "Category:Fluid_mechanics"),
    ("physics", "Category:Electricity"),
    ("physics", "Category:Magnetism"),
    ("chemistry", "Category:Chemical_bonding"),
    ("chemistry", "Category:Chemical_reactions"),
    ("chemistry", "Category:Acids_and_bases"),
    ("chemistry", "Category:Organic_chemistry"),
    ("chemistry", "Category:Periodic_table"),
    ("chemistry", "Category:States_of_matter"),
    ("chemistry", "Category:Electrochemistry"),
    ("chemistry", "Category:Chemical_thermodynamics"),
    ("chemistry", "Category:Stoichiometry"),
    ("chemistry", "Category:Solutions"),
    ("biology", "Category:Cell_biology"),
    ("biology", "Category:Genetics"),
    ("biology", "Category:Evolution"),
    ("biology", "Category:Ecology"),
    ("biology", "Category:Photosynthesis"),
    ("biology", "Category:Human_anatomy"),
    ("biology", "Category:Immunology"),
    ("biology", "Category:Microbiology"),
    ("biology", "Category:Botany"),
    ("biology", "Category:Zoology"),
    ("biology", "Category:Molecular_biology"),
    ("biology", "Category:Biochemistry"),
    ("earth_science", "Category:Plate_tectonics"),
    ("earth_science", "Category:Weather"),
    ("earth_science", "Category:Climate"),
    ("earth_science", "Category:Geology"),
    ("earth_science", "Category:Hydrology"),
    ("earth_science", "Category:Minerals"),
    ("earth_science", "Category:Rocks"),
    ("earth_science", "Category:Atmosphere_of_Earth"),
    ("earth_science", "Category:Fossils"),
    ("earth_science", "Category:Soil"),
    ("astronomy", "Category:Solar_System"),
    ("astronomy", "Category:Stars"),
    ("astronomy", "Category:Galaxies"),
    ("astronomy", "Category:Planetary_science"),
    ("astronomy", "Category:Cosmology"),
    ("cs_engineering", "Category:Algorithms"),
    ("cs_engineering", "Category:Data_structures"),
    ("cs_engineering", "Category:Computer_architecture"),
    ("cs_engineering", "Category:Operating_systems"),
    ("cs_engineering", "Category:Computer_networking"),
    ("cs_engineering", "Category:Electrical_engineering"),
    ("cs_engineering", "Category:Materials_science"),
    ("cs_engineering", "Category:Control_theory"),
    ("math_stats", "Category:Probability_theory"),
    ("math_stats", "Category:Statistical_inference"),
    ("math_stats", "Category:Linear_algebra"),
    ("math_stats", "Category:Calculus"),
    ("math_stats", "Category:Number_theory"),
    ("math_stats", "Category:Combinatorics"),
    ("math_stats", "Category:Mathematical_logic"),
    ("economics", "Category:Microeconomics"),
    ("economics", "Category:Macroeconomics"),
    ("economics", "Category:Financial_markets"),
    ("economics", "Category:Corporate_finance"),
    ("economics", "Category:Game_theory"),
    ("economics", "Category:Monetary_economics"),
    ("economics", "Category:Accounting"),
    ("law", "Category:Contract_law"),
    ("law", "Category:Tort_law"),
    ("law", "Category:Criminal_law"),
    ("law", "Category:Constitutional_law"),
    ("law", "Category:Property_law"),
    ("law", "Category:Evidence_law"),
    ("law", "Category:International_law"),
    ("psychology", "Category:Cognitive_psychology"),
    ("psychology", "Category:Developmental_psychology"),
    ("psychology", "Category:Social_psychology"),
    ("psychology", "Category:Neuroscience"),
    ("psychology", "Category:Behavioral_psychology"),
    ("philosophy", "Category:Epistemology"),
    ("philosophy", "Category:Ethics"),
    ("philosophy", "Category:Logic"),
    ("philosophy", "Category:Metaphysics"),
    ("philosophy", "Category:Political_philosophy"),
    ("history", "Category:World_history"),
    ("history", "Category:Ancient_history"),
    ("history", "Category:Modern_history"),
    ("history", "Category:History_of_science"),
    ("medicine", "Category:Pharmacology"),
    ("medicine", "Category:Pathology"),
    ("medicine", "Category:Physiology"),
    ("medicine", "Category:Endocrinology"),
    ("medicine", "Category:Cardiology"),
]


def api_get(params: dict, timeout: float = 12.0) -> dict:
    q = urllib.parse.urlencode(params)
    url = f"https://en.wikipedia.org/w/api.php?{q}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8", errors="ignore"))
        except Exception:
            time.sleep(0.35 * (attempt + 1))
    return {}


def fetch_extract_batch(batch: list[tuple[str, str]]) -> list[dict]:
    titles = [t for _, t in batch]
    dom_map = {t.lower(): d for d, t in batch}
    time.sleep(0.04)
    try:
        data = api_get({
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": "max",
            "exchars": "1200",
            "redirects": "1",
            "titles": "|".join(titles),
            "format": "json",
        })
        pages = data.get("query", {}).get("pages", {})
        res = []
        for _, p in pages.items():
            title = p.get("title", "").strip()
            ext = re.sub(r"\s+", " ", p.get("extract", "")).strip()
            if title and len(ext) >= 90 and "may refer to:" not in ext[:160]:
                res.append({
                    "title": title,
                    "domain": dom_map.get(title.lower(), batch[0][0]),
                    "text": ext,
                })
        return res
    except Exception:
        return []


def fetch_cat_members(domain: str, cat: str, limit: int = 80) -> list[tuple[str, str]]:
    time.sleep(0.03)
    try:
        data = api_get({
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat,
            "cmtype": "page",
            "cmlimit": str(limit),
            "format": "json",
        })
        out = []
        for m in data.get("query", {}).get("categorymembers", []):
            title = m.get("title", "")
            if title and ":" not in title and not title.startswith("List of"):
                out.append((domain, title))
        return out
    except Exception:
        return []


def main():
    t0 = time.time()
    print(f"[O2-Atlas] Fetching category members across {len(WIKI_CATEGORIES)} authoritative textbook categories...")
    all_pairs: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_cat_members, d, c, 80) for d, c in WIKI_CATEGORIES]
        for fut in concurrent.futures.as_completed(futs):
            all_pairs.extend(fut.result())

    # Deduplicate titles preserving domain
    seen = set()
    uniq: list[tuple[str, str]] = []
    for d, t in all_pairs:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            uniq.append((d, t))
    print(f"[O2-Atlas] Discovered {len(uniq)} unique textbook/encyclopedia topics in {time.time()-t0:.1f}s. Fetching extracts in 20-page batches...")

    batches = [uniq[i:i + 20] for i in range(0, len(uniq), 20)]
    records: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_extract_batch, b) for b in batches]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            records.extend(fut.result())
            if idx % 50 == 0 or idx == len(batches):
                print(f"  [Batch {idx}/{len(batches)}] {len(records)} clean articles harvested ({time.time()-t0:.1f}s)")

    # Final dedup by normalized title
    final_seen = set()
    final_recs = []
    by_dom: dict[str, int] = {}
    for r in records:
        k = r["title"].lower()
        if k not in final_seen:
            final_seen.add(k)
            final_recs.append(r)
            by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in final_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sz_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"[O2-Atlas] DONE! {len(final_recs)} authoritative reference articles ({sz_mb:.2f} MB) saved -> {OUT_PATH} in {time.time()-t0:.1f}s")
    print("  By domain:", json.dumps(by_dom, indent=2))


if __name__ == "__main__":
    main()
