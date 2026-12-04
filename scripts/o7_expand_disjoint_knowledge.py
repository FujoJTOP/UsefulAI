#!/usr/bin/env python3
"""
Ude Alpha — Proposal 29 Disjoint Knowledge & Textbook Harvester (`o7_expand_disjoint_knowledge.py`)
===================================================================================================
100% STRICT ZERO-LEAKAGE:
  - NEVER touches data/aa_benchmarks/, cais/mmlu, TIGER-Lab/MMLU-Pro, ARC-Challenge,
    GSM8K test, or MATH-500!
  - Streams ONLY strictly disjoint public training splits and open college textbooks:
    1. derek-thomas/ScienceQA (train split ONLY -> science MCQs + lectures/explanations)
    2. coastalcph/lex_glue (case_hold/train ONLY -> legal reasoning MCQs + principles)
    3. open-phi/textbooks + SciPhi/textbooks-are-all-you-need-lite (14-domain college textbooks!)
    4. EleutherAI/hendrycks_math (train splits ONLY across all 7 subjects -> disjoint dev set)
    5. ChilleD/SVAMP (train split ONLY -> disjoint arithmetic word problems)
"""
import io
import json
import os
import re
import time
from collections import Counter

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_url

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISJOINT_DIR = os.path.join(ROOT_DIR, "data", "o2_disjoint_train")
SCI_SENT_PATH = os.path.join(ROOT_DIR, "data", "o2_science_sentences.jsonl")
ACAD_SENT_PATH = os.path.join(ROOT_DIR, "data", "o2_academic_sentences.jsonl")
os.makedirs(DISJOINT_DIR, exist_ok=True)


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session):
        self.sess = session
        r = self.sess.head(url, allow_redirects=True, timeout=25)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        tail_sz = min(self.size, 262144)
        self.tail_start = self.size - tail_sz
        rt = self.sess.get(self.url, headers={"Range": f"bytes={self.tail_start}-{self.size - 1}"}, timeout=35)
        rt.raise_for_status()
        self.tail_buf = rt.content

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size: return b""
        if n < 0 or self.pos + n > self.size: n = self.size - self.pos
        if self.pos >= self.tail_start:
            off = self.pos - self.tail_start
            data = self.tail_buf[off : off + n]
            self.pos += len(data)
            return data
        end = self.pos + n - 1
        for attempt in range(4):
            try:
                r = self.sess.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=40)
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 3: raise
                time.sleep(0.5 * (attempt + 1))
        return b""


def split_clean_sentences(text: str, min_len: int = 38, max_len: int = 320) -> list[str]:
    if not text:
        return []
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = s.strip()
        if min_len <= len(s) <= max_len and s[0].isalpha():
            if not any(b in s.lower() for b in ("http://", "https://", "copyright", "isbn", "chapter ", "figure ", "table ", "exercise ", "click here", "subscribe")):
                out.append(s)
    return out


SCI_KW = (
    "energy", "force", "gravity", "friction", "mass", "velocity", "acceleration", "momentum",
    "voltage", "current", "circuit", "magnet", "wavelength", "frequency", "refraction", "reflection",
    "atom", "electron", "proton", "neutron", "molecule", "chemical", "reaction", "acid", "base",
    "enzyme", "cell", "mitochondria", "chloroplast", "photosynthesis", "respiration", "dna", "rna",
    "gene", "chromosome", "mitosis", "meiosis", "evolution", "ecosystem", "food web", "producer",
    "consumer", "decomposer", "tectonic", "earthquake", "volcano", "erosion", "weathering", "sedimentary",
    "igneous", "metamorphic", "atmosphere", "climate", "weather", "planet", "orbit", "moon", "tide",
    "evaporation", "condensation", "precipitation", "density", "buoyancy", "thermodynamic", "entropy",
    "catalyst", "isotope", "osmosis", "diffusion", "neuron", "hormone", "immune", "bacteria", "virus",
    "adaptation", "natural selection", "predator", "prey", "habitat", "fossil", "mineral", "soil",
    "thermal", "conduction", "convection", "radiation", "insulator", "conductor", "boiling", "melting",
    "freezing", "vapor", "liquid", "solid", "gas", "mixture", "solution", "compound", "element",
    "periodic table", "hypothesis", "independent variable", "dependent variable", "control group",
)

ACAD_DOM_KW = {
    "law": ("statute", "constitution", "plaintiff", "defendant", "tort", "contract", "jurisdiction", "precedent", "amendment", "litigation", "negligence", "fiduciary", "felony", "court held", "hearsay", "injunction", "estoppel", "mens rea", "stare decisis", "due process", "probable cause", "consideration", "breach of", "strict liability", "defamation"),
    "economics": ("gdp", "inflation", "monetary policy", "fiscal policy", "elasticity", "marginal cost", "opportunity cost", "supply and demand", "equilibrium price", "comparative advantage", "tariff", "central bank", "macroeconomic", "microeconomic", "monopoly", "oligopoly", "externality", "deadweight loss", "consumer surplus", "phillips curve", "is-lm", "gdp deflator", "cpi"),
    "business": ("balance sheet", "income statement", "cash flow", "depreciation", "capm", "wacc", "net present value", "return on equity", "dividend", "amortization", "inventory", "break-even", "stakeholder", "goodwill", "liquidity", "solvency", "operating leverage", "hedging", "bond yield", "annuity", "cost of capital", "marketing mix", "supply chain"),
    "psychology": ("cognitive", "conditioning", "neurotransmitter", "hippocampus", "amygdala", "dopamine", "serotonin", "perception", "short-term memory", "operant", "classical conditioning", "piaget", "freud", "attachment theory", "conformity", "cognitive dissonance", "reinforcement", "schema", "prefrontal cortex", "psychotherapy", "schizophrenia", "bipolar"),
    "philosophy": ("epistemology", "metaphysics", "utilitarianism", "deontology", "categorical imperative", "kant", "aristotle", "plato", "descartes", "empiricism", "rationalism", "existentialism", "syllogism", "fallacy", "consequentialism", "virtue ethics", "nihilism", "phenomenology", "stoicism", "social contract", "rawls", "hume", "locke", "spinoza"),
    "history": ("treaty", "dynasty", "empire", "revolution", "renaissance", "reformation", "industrial revolution", "cold war", "constitution", "parliament", "civil war", "colonial", "medieval", "antiquity", "feudalism", "enlightenment", "imperialism", "decolonization", "reconstruction", "mesopotamia", "byzantine", "ottoman"),
    "engineering": ("torque", "stress", "strain", "young's modulus", "bernoulli", "reynolds number", "heat transfer", "conduction", "convection", "radiation", "transistor", "amplifier", "fourier", "laplace", "control system", "feedback loop", "beam bending", "moment of inertia", "thermodynamics", "rankine", "brayton", "carnot", "semiconductor", "mosfet"),
    "computer_science": ("algorithm", "complexity", "binary tree", "hash table", "graph", "dynamic programming", "operating system", "deadlock", "virtual memory", "tcp", "compiler", "turing machine", "recursion", "normalization", "np-complete", "semaphore", "cache coherence", "pipelining", "b-tree", "dijkstra", "quicksort", "automaton", "regular expression"),
    "health": ("diagnosis", "pathology", "antibiotic", "hypertension", "diabetes", "metabolism", "cardiovascular", "respiratory", "pharmacology", "receptor", "syndrome", "inflammation", "biopsy", "prognosis", "pathogen", "antibody", "antigen", "neoplasm", "ischemia", "arrhythmia", "glomerular", "endocrine", "hematology"),
    "chemistry": ("molarity", "stoichiometry", "oxidation", "reduction", "equilibrium constant", "gibbs", "le chatelier", "covalent", "ionic bond", "electronegativity", "orbital", "titration", "buffer", "isomer", "enthalpy", "activation energy", "arrhenius", "nernst", "rate law", "hybridization", "nucleophile", "electrophile", "stereoisomer"),
    "physics": ("quantum", "relativity", "maxwell", "coulomb", "faraday", "ohm's law", "kirchhoff", "newton's", "kepler", "snell's law", "doppler", "harmonic oscillator", "angular momentum", "capacitance", "inductance", "wavefunction", "heisenberg", "lorentz", "magnetic flux", "electromagnetic", "diffraction", "interference", "photoelectric"),
    "biology": ("transcription", "translation", "ribosome", "atp", "glycolysis", "krebs cycle", "natural selection", "hardy-weinberg", "speciation", "homeostasis", "synapse", "action potential", "allele", "phenotype", "genotype", "operon", "epigenetics", "cytoskeleton", "endoplasmic reticulum", "golgi", "apoptosis", "phylogeny"),
}


def load_existing_hashes(path: str) -> set[str]:
    seen = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    t = json.loads(line).get("text", "").strip().lower()
                    if t:
                        seen.add(t[:120])
                except Exception:
                    pass
    return seen


def main():
    t0 = time.time()
    sess = requests.Session()
    api = HfApi()

    sci_seen = load_existing_hashes(SCI_SENT_PATH)
    acad_seen = load_existing_hashes(ACAD_SENT_PATH)
    new_sci: list[dict] = []
    new_acad: list[dict] = []

    def add_sci(s: str, src: str):
        k = s.strip().lower()[:120]
        if k not in sci_seen and len(s) >= 35:
            sci_seen.add(k)
            new_sci.append({"text": s.strip(), "source": src})

    def add_acad(s: str, dom: str, src: str):
        k = s.strip().lower()[:120]
        if k not in acad_seen and len(s) >= 38:
            acad_seen.add(k)
            new_acad.append({"text": s.strip(), "domain": dom, "source": src})

    # =========================================================================
    # 1. ScienceQA (train split ONLY — ZERO test leak! Text-only science items)
    # =========================================================================
    sqa_out = os.path.join(DISJOINT_DIR, "scienceqa_train.jsonl")
    try:
        url = hf_hub_url("derek-thomas/ScienceQA", "data/train-00000-of-00001-1028f23e353fbe3e.parquet", repo_type="dataset")
        rf = HttpRangeFile(url, sess)
        pf = pq.ParquetFile(rf)
        cols = [c for c in ["question", "choices", "answer", "hint", "lecture", "solution", "subject", "topic", "grade"] if c in pf.schema.names]
        tbl = pf.read(columns=cols)
        n_rows = tbl.num_rows
        sqa_kept = 0
        with open(sqa_out, "w", encoding="utf-8") as fw:
            for i in range(n_rows):
                subj = str(tbl["subject"][i].as_py() or "")
                q = str(tbl["question"][i].as_py() or "").strip()
                choices = tbl["choices"][i].as_py() or []
                ans = tbl["answer"][i].as_py()
                hint = str(tbl["hint"][i].as_py() or "").strip()
                lec = str(tbl["lecture"][i].as_py() or "").strip()
                sol = str(tbl["solution"][i].as_py() or "").strip()
                # Extract clean lecture & causal explanation sentences into science/academic corpora!
                for blk in (lec, sol):
                    for s in split_clean_sentences(blk, 35, 300):
                        if subj == "natural science":
                            add_sci(s, "scienceqa_lecture")
                        else:
                            add_acad(s, "general", "scienceqa_lecture")
                # Keep text-self-contained MCQs (skip image-dependent "look at the picture" items)
                full_q = f"{hint} {q}".strip() if hint else q
                ql = full_q.lower()
                if (
                    isinstance(choices, list)
                    and 2 <= len(choices) <= 6
                    and isinstance(ans, int)
                    and 0 <= ans < len(choices)
                    and len(full_q) >= 20
                    and not any(k in ql for k in ("picture", "image", "photograph", "map below", "shown below", "shown above", "highlighted"))
                ):
                    fw.write(json.dumps({
                        "question": full_q,
                        "choices": [str(c) for c in choices],
                        "answer": ans,
                        "subject": subj,
                        "lecture": lec[:400],
                    }, ensure_ascii=False) + "\n")
                    sqa_kept += 1
        print(f"[1/5 ScienceQA-train] kept {sqa_kept} text MCQs | +{len(new_sci)} sci sentences | ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[1/5 ScienceQA WARN] {e}", flush=True)

    # =========================================================================
    # 2. LexGLUE CaseHOLD (train split ONLY -> real legal reasoning MCQs!)
    # =========================================================================
    ch_out = os.path.join(DISJOINT_DIR, "casehold_train.jsonl")
    try:
        url = hf_hub_url("coastalcph/lex_glue", "case_hold/train-00000-of-00001.parquet", repo_type="dataset")
        rf = HttpRangeFile(url, sess)
        pf = pq.ParquetFile(rf)
        tbl = pf.read()
        ch_kept = 0
        with open(ch_out, "w", encoding="utf-8") as fw:
            for i in range(min(tbl.num_rows, 12000)):
                ctx = str(tbl["context"][i].as_py() or "").strip()
                ends = tbl["endings"][i].as_py() or []
                lbl = tbl["label"][i].as_py()
                if ctx and isinstance(ends, list) and len(ends) >= 4 and isinstance(lbl, int) and 0 <= lbl < len(ends):
                    fw.write(json.dumps({
                        "question": ctx[:650],
                        "choices": [str(e)[:240] for e in ends],
                        "answer": lbl,
                    }, ensure_ascii=False) + "\n")
                    ch_kept += 1
                    # Also harvest authoritative legal holding statements into Law textbook sentences!
                    if ch_kept <= 6000:
                        gold_h = str(ends[lbl]).strip()
                        if 40 <= len(gold_h) <= 280:
                            add_acad(gold_h, "law", "casehold_train")
        print(f"[2/5 CaseHOLD-train] kept {ch_kept} legal MCQs | total new_acad={len(new_acad)} | ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[2/5 CaseHOLD WARN] {e}", flush=True)

    # =========================================================================
    # 3. Open-Phi Textbooks + SciPhi Textbooks (14-Domain College Textbooks!)
    # =========================================================================
    dom_counts = Counter()
    CAP_PER_DOM = 8500
    CAP_SCI_EXTRA = 50000
    tb_sources = [
        ("open-phi/textbooks", "data/train-00000-of-00001-b513d9e388d56453.parquet", "markdown", 14000),
        ("SciPhi/textbooks-are-all-you-need-lite", "data/train-00000-of-00007-eb50287110fc883d.parquet", "completion", 14000),
        ("SciPhi/textbooks-are-all-you-need-lite", "data/train-00001-of-00007-046f12126f63c8d6.parquet", "completion", 14000),
    ]
    for repo, fname, col_pref, max_docs in tb_sources:
        try:
            url = hf_hub_url(repo, fname, repo_type="dataset")
            rf = HttpRangeFile(url, sess)
            pf = pq.ParquetFile(rf)
            col = col_pref if col_pref in pf.schema.names else pf.schema.names[0]
            seen_docs = 0
            for rg in range(pf.num_row_groups):
                if seen_docs >= max_docs:
                    break
                tbl = pf.read_row_group(rg, columns=[col])
                for i in range(tbl.num_rows):
                    if seen_docs >= max_docs:
                        break
                    seen_docs += 1
                    txt = str(tbl[col][i].as_py() or "")
                    if len(txt) < 200:
                        continue
                    low = txt.lower()
                    # Classify doc quickly into academic domain & science eligibility
                    best_dom, best_hits = None, 0
                    for dname, kws in ACAD_DOM_KW.items():
                        if dom_counts[dname] >= CAP_PER_DOM:
                            continue
                        hits = sum(1 for kw in kws if kw in low)
                        if hits > best_hits:
                            best_hits = hits
                            best_dom = dname
                    is_sci_doc = (len(new_sci) < CAP_SCI_EXTRA) and (sum(1 for kw in SCI_KW if kw in low) >= 3)
                    if best_hits < 2 and not is_sci_doc:
                        continue
                    sents = split_clean_sentences(txt, 42, 300)
                    added_doc = 0
                    for s in sents:
                        sl = s.lower()
                        if is_sci_doc and len(new_sci) < CAP_SCI_EXTRA and any(kw in sl for kw in SCI_KW):
                            add_sci(s, repo)
                            added_doc += 1
                        if best_dom and best_hits >= 2 and dom_counts[best_dom] < CAP_PER_DOM:
                            if any(kw in sl for kw in ACAD_DOM_KW[best_dom]):
                                add_acad(s, best_dom, repo)
                                dom_counts[best_dom] += 1
                                added_doc += 1
                        if added_doc >= 10:
                            break
            print(f"[3/5 Textbooks {repo}/{os.path.basename(fname)}] docs={seen_docs} | +sci={len(new_sci)} | +acad={len(new_acad)} | ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[3/5 Textbooks WARN {repo}] {e}", flush=True)

    # Append strictly deduplicated new sentences to o2_science_sentences.jsonl & o2_academic_sentences.jsonl
    if new_sci:
        with open(SCI_SENT_PATH, "a", encoding="utf-8") as fw:
            for item in new_sci:
                fw.write(json.dumps(item, ensure_ascii=False) + "\n")
    if new_acad:
        with open(ACAD_SENT_PATH, "a", encoding="utf-8") as fw:
            for item in new_acad:
                fw.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[Appended Sentences] +{len(new_sci)} science | +{len(new_acad)} academic | dom_dist={dict(dom_counts)}", flush=True)

    # =========================================================================
    # 4. Full Disjoint EleutherAI/hendrycks_math TRAIN splits (7,500 items, ZERO test!)
    # =========================================================================
    math7500_out = os.path.join(DISJOINT_DIR, "hendrycks_math_train_7500.jsonl")
    if not os.path.exists(math7500_out) or os.path.getsize(math7500_out) < 1_000_000:
        try:
            files = [f for f in api.list_repo_files("EleutherAI/hendrycks_math", repo_type="dataset") if "train-" in f and f.endswith(".parquet")]
            tot_m = 0
            with open(math7500_out, "w", encoding="utf-8") as fw:
                for fpath in sorted(files):
                    url = hf_hub_url("EleutherAI/hendrycks_math", fpath, repo_type="dataset")
                    rf = HttpRangeFile(url, sess)
                    tbl = pq.ParquetFile(rf).read()
                    for i in range(tbl.num_rows):
                        row = {
                            "problem": str(tbl["problem"][i].as_py() or ""),
                            "level": str(tbl["level"][i].as_py() or ""),
                            "type": str(tbl["type"][i].as_py() or ""),
                            "solution": str(tbl["solution"][i].as_py() or ""),
                        }
                        fw.write(json.dumps(row, ensure_ascii=False) + "\n")
                        tot_m += 1
            print(f"[4/5 Hendrycks MATH-train] saved {tot_m} strictly disjoint train items -> {math7500_out} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[4/5 MATH-train WARN] {e}", flush=True)

    # =========================================================================
    # 5. ChilleD/SVAMP TRAIN split ONLY (disjoint word math!)
    # =========================================================================
    svamp_out = os.path.join(DISJOINT_DIR, "svamp_train.jsonl")
    if not os.path.exists(svamp_out) or os.path.getsize(svamp_out) < 50_000:
        try:
            url = hf_hub_url("ChilleD/SVAMP", "data/train-00000-of-00001.parquet", repo_type="dataset")
            rf = HttpRangeFile(url, sess)
            tbl = pq.ParquetFile(rf).read()
            tot_sv = 0
            with open(svamp_out, "w", encoding="utf-8") as fw:
                for i in range(tbl.num_rows):
                    body = str(tbl["Body"][i].as_py() or "").strip()
                    q = str(tbl["Question"][i].as_py() or "").strip()
                    ans = tbl["Answer"][i].as_py()
                    eq = str(tbl["Equation"][i].as_py() or "").strip()
                    fw.write(json.dumps({
                        "question": f"{body} {q}".strip(),
                        "answer": str(ans),
                        "equation": eq,
                    }, ensure_ascii=False) + "\n")
                    tot_sv += 1
            print(f"[5/5 SVAMP-train] saved {tot_sv} strictly disjoint train items -> {svamp_out} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[5/5 SVAMP-train WARN] {e}", flush=True)

    print(f"[DONE] Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
