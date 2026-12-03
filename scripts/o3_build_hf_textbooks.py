#!/usr/bin/env python3
"""
Ude Alpha O3 — Disjoint Big-Tech HuggingFace Textbook & Science Sentence Harvester
==================================================================================
100% ZERO-LEAKAGE (NEVER touches data/aa_benchmarks/, MMLU-Pro, ARC-Challenge, or MMLU!).
Streams fresh, authoritative college & K-12 textbooks directly via HTTP Range Parquet reads:
  1. HuggingFaceTB/smollm-corpus (cosmopedia-v2 textbooks across STEM, Law, Econ, Psych, History, Phil)
  2. HuggingFaceFW/fineweb-edu (sample/10BT high-quality educational web)
  3. wikimedia/wikipedia (20231101.en authoritative encyclopedia articles)

Outputs on E:\math:
  - data/o3_hf_science_extra.jsonl   (~45,000 high-signal K-12 & college science causal sentences)
  - data/o3_hf_academic_extra.jsonl  (~80,000 high-signal 12-domain college textbook sentences)
"""
import io
import json
import os
import re
import time

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_url

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCI_OUT = os.path.join(ROOT_DIR, "data", "o3_hf_science_extra.jsonl")
ACAD_OUT = os.path.join(ROOT_DIR, "data", "o3_hf_academic_extra.jsonl")


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, session: requests.Session):
        self.sess = session
        r = self.sess.head(url, allow_redirects=True, timeout=20)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        tail_sz = min(self.size, 262144)
        self.tail_start = self.size - tail_sz
        rt = self.sess.get(
            self.url,
            headers={"Range": f"bytes={self.tail_start}-{self.size - 1}"},
            timeout=30,
        )
        rt.raise_for_status()
        self.tail_buf = rt.content

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if self.pos >= self.tail_start:
            off = self.pos - self.tail_start
            data = self.tail_buf[off : off + n]
            self.pos += len(data)
            return data
        end = self.pos + n - 1
        for attempt in range(4):
            try:
                r = self.sess.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=35,
                )
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(0.5 * (attempt + 1))
        return b""


SCI_KW = (
    "energy", "force", "gravity", "friction", "mass", "velocity", "acceleration", "momentum",
    "voltage", "current", "circuit", "magnet", "wavelength", "frequency", "refraction", "photon",
    "atom", "electron", "proton", "neutron", "molecule", "chemical", "reaction", "acid", "base",
    "ph ", "oxide", "enzyme", "cell", "mitochondria", "chloroplast", "photosynthesis", "dna",
    "rna", "gene", "chromosome", "mitosis", "meiosis", "evolution", "ecosystem", "food web",
    "tectonic", "earthquake", "volcano", "erosion", "weathering", "atmosphere", "climate",
    "planet", "orbit", "solar system", "gravity", "evaporation", "condensation", "density",
    "buoyancy", "thermodynamic", "entropy", "enthalpy", "catalyst", "isotope", "valence",
    "osmosis", "diffusion", "neuron", "hormone", "immune", "bacteria", "virus", "fungi",
)

ACAD_DOM_KW = {
    "law": ("statute", "constitution", "plaintiff", "defendant", "tort", "contract", "jurisdiction", "precedent", "amendment", "litigation", "negligence", "fiduciary", "felony", "court held"),
    "economics": ("gdp", "inflation", "monetary policy", "fiscal policy", "elasticity", "marginal cost", "opportunity cost", "supply and demand", "equilibrium price", "comparative advantage", "tariff", "central bank", "macroeconomic"),
    "business": ("balance sheet", "income statement", "cash flow", "depreciation", "capm", "wacc", "net present value", "return on equity", "dividend", "amortization", "inventory", "break-even", "stakeholder"),
    "psychology": ("cognitive", "conditioning", "neurotransmitter", "hippocampus", "amygdala", "dopamine", "serotonin", "perception", "short-term memory", "operant", "classical conditioning", "piaget", "freud", "attachment theory"),
    "philosophy": ("epistemology", "metaphysics", "utilitarianism", "deontology", "categorical imperative", "kant", "aristotle", "plato", "descartes", "empiricism", "rationalism", "existentialism", "syllogism", "fallacy"),
    "history": ("treaty", "dynasty", "empire", "revolution", "renaissance", "reformation", "industrial revolution", "cold war", "constitution", "parliament", "civil war", "colonial", "medieval", "antiquity"),
    "engineering": ("torque", "stress", "strain", "young's modulus", "bernoulli", "reynolds number", "heat transfer", "conduction", "convection", "radiation", "transistor", "amplifier", "fourier", "laplace", "control system"),
    "computer_science": ("algorithm", "complexity", "binary tree", "hash table", "graph", "dynamic programming", "operating system", "deadlock", "virtual memory", "tcp", "compiler", "turing machine", "recursion", "normalization"),
    "health": ("diagnosis", "pathology", "antibiotic", "hypertension", "diabetes", "metabolism", "cardiovascular", "respiratory", "pharmacology", "receptor", "syndrome", "inflammation", "biopsy", "prognosis"),
    "chemistry": ("molarity", "stoichiometry", "oxidation", "reduction", "equilibrium constant", "gibbs", "le chatelier", "covalent", "ionic bond", "electronegativity", "orbital", "titration", "buffer", "isomer"),
    "physics": ("quantum", "relativity", "maxwell", "coulomb", "faraday", "ohm's law", "kirchhoff", "newton's", "kepler", "snell's law", "doppler", "harmonic oscillator", "angular momentum", "capacitance", "inductance"),
    "biology": ("transcription", "translation", "ribosome", "atp", "glycolysis", "krebs cycle", "natural selection", "hardy-weinberg", "speciation", "homeostasis", "synapse", "action potential", "allele", "phenotype"),
}


def split_clean_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 40:
        return []
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text):
        s = s.strip()
        if 35 <= len(s) <= 360 and sum(c.isalpha() for c in s) >= 24:
            if not any(bad in s.lower() for bad in ("http://", "https://", "click here", "subscribe", "copyright", "isbn", "all rights reserved")):
                out.append(s)
    return out


def classify_doc(text: str) -> tuple[bool, str | None]:
    low = text[:2000].lower()
    sci_hits = sum(1 for k in SCI_KW if k in low)
    best_dom, best_cnt = None, 0
    for dom, kws in ACAD_DOM_KW.items():
        c = sum(1 for k in kws if k in low)
        if c > best_cnt:
            best_cnt = c
            best_dom = dom
    is_sci = sci_hits >= 2 or best_dom in ("physics", "chemistry", "biology")
    acad_dom = best_dom if best_cnt >= 1 else None
    return is_sci, acad_dom


def main():
    t0 = time.time()
    sess = requests.Session()
    sess.headers.update({"User-Agent": "UdeAlpha-O3-TextbookHarvester/1.0"})

    sci_rows = []
    acad_rows = []
    seen_sci = set()
    seen_acad = set()

    SCI_CAP = 55000
    ACAD_CAP = 95000

    sources = [
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00000-of-00104.parquet", "text", 4500),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00001-of-00104.parquet", "text", 4500),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00002-of-00104.parquet", "text", 4500),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00003-of-00104.parquet", "text", 4500),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00004-of-00104.parquet", "text", 4500),
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", "text", 4500),
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet", "text", 4500),
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/002_00000.parquet", "text", 4500),
        ("wikimedia/wikipedia", "20231101.en/train-00000-of-00041.parquet", "text", 4500),
        ("wikimedia/wikipedia", "20231101.en/train-00001-of-00041.parquet", "text", 4500),
        ("wikimedia/wikipedia", "20231101.en/train-00002-of-00041.parquet", "text", 4500),
    ]

    for repo, shard, col, max_docs in sources:
        if len(sci_rows) >= SCI_CAP and len(acad_rows) >= ACAD_CAP:
            break
        try:
            url = hf_hub_url(repo_id=repo, filename=shard, repo_type="dataset")
            rf = HttpRangeFile(url, sess)
            pf = pq.ParquetFile(rf)
            cols = [col] + (["title"] if "title" in pf.schema.names else [])
            docs_read = 0
            for rg in range(pf.num_row_groups):
                if docs_read >= max_docs or (len(sci_rows) >= SCI_CAP and len(acad_rows) >= ACAD_CAP):
                    break
                tbl = pf.read_row_group(rg, columns=cols)
                texts = tbl.column(col).to_pylist()
                titles = tbl.column("title").to_pylist() if "title" in cols else [""] * len(texts)
                for txt, title in zip(texts, titles):
                    if docs_read >= max_docs:
                        break
                    docs_read += 1
                    if not txt or len(txt) < 120:
                        continue
                    is_sci, acad_dom = classify_doc(txt)
                    if not is_sci and not acad_dom:
                        continue
                    sents = split_clean_sentences(txt[:4500])[:14]
                    t_clean = (title or "").strip()[:80]
                    if is_sci and len(sci_rows) < SCI_CAP:
                        for s in sents:
                            k = s.lower()[:100]
                            if k not in seen_sci:
                                seen_sci.add(k)
                                sci_rows.append({"domain": "hf_science", "title": t_clean or "HF-Science", "text": s})
                                if len(sci_rows) >= SCI_CAP:
                                    break
                    if acad_dom and len(acad_rows) < ACAD_CAP:
                        for s in sents:
                            k = s.lower()[:100]
                            if k not in seen_acad:
                                seen_acad.add(k)
                                acad_rows.append({"domain": acad_dom, "title": t_clean or f"HF-{acad_dom}", "text": s})
                                if len(acad_rows) >= ACAD_CAP:
                                    break
            print(f"  [HF-Stream] {repo}/{shard}: docs={docs_read} | sci={len(sci_rows):,} | acad={len(acad_rows):,} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  [HF-Stream WARN] {repo}/{shard}: {e}", flush=True)

    with open(SCI_OUT, "w", encoding="utf-8") as f:
        for r in sci_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(ACAD_OUT, "w", encoding="utf-8") as f:
        for r in acad_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[O3-Textbooks] DONE! sci={len(sci_rows):,} ({os.path.getsize(SCI_OUT)/1e6:.1f} MB) | "
        f"acad={len(acad_rows):,} ({os.path.getsize(ACAD_OUT)/1e6:.1f} MB) in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
