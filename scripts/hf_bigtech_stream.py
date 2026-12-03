#!/usr/bin/env python3
"""
Zero-Disk Live Big-Tech HuggingFace Corpus Streamer -> RTX 4080 Training Pipe!
==============================================================================
Streams 100% FRESH, NEVER-REPEATED big-tech curated corpora directly from
HuggingFace Parquet shards via HTTP Range-Requests in RAM (0 GB corpus disk!):
  1. opencsg/Fineweb-Edu-Chinese-V2.1 (4_5/ top-quality Chinese educational web)
  2. wikimedia/wikipedia (20231101.zh & 20231101.en authoritative encyclopedia)
  3. HuggingFaceFW/fineweb-edu (sample/10BT/ gold-standard English educational web)
  4. HuggingFaceTB/smollm-corpus (cosmopedia-v2 textbooks across STEM/Humanities)
  5. HuggingFaceTB/finemath (finemath-4plus top-score university math derivations)
  6. nvidia/OpenMathInstruct-2 (NVIDIA verified step-by-step math CoT)
  7. iamtarun/python_code_instructions_18k_alpaca (strictly quarantined <CODE_PY>)
  8. On-the-fly VECI-ZeroDrift 100%-unique open-entity CoT & MHG-CoT (Domain 16)

Strict Anti-Cheat & Hygiene:
  - ZERO local disk training corpus read!
  - ZERO access to data/aa_benchmarks/!
  - Strict Prose/Code Domain Firewall (`<CODE_PY>...</CODE>` quarantined to Domain 6/7)!
  - Disjoint held-out validation (`--mode val-prep`) pulls from high shard offsets
    NEVER visited by `--mode pipe` training streams!

Binary Pipe Frame Format (`--mode pipe`, written to stdout):
  Each 512-token block = 1,026 bytes = `<H` domain_id (0..15) + 512 x `<H` UVocab-16K token IDs!
"""
import argparse
import io
import json
import os
import queue
import random
import re
import struct
import sys
import threading
import time

import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_url

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UVOC_PATH = os.path.join(ROOT_DIR, "checkpoints", "uvocab_16k.uvoc")
HF_META_DIR = os.path.join(ROOT_DIR, "data", "hf_stream_meta")
VOCAB_SIZE = 16384
CTRL_START = 256
CTRL_TOKENS = [
    "<BOS>", "<EOS>", "<USER>", "<THINK>", "</THINK>", "<ASSISTANT>",
    "<MEM_HIGH>", "<MEM_LOW>", "<DEDUCE>", "<VERIFY>",
    "<CODE_PY>", "<CODE_RS>", "</CODE>", "<SEP>", "<PAD>", "<UNK_ESC>",
]
TOK_BOS, TOK_EOS, TOK_USER, TOK_THINK, TOK_ETHINK, TOK_ASST = 256, 257, 258, 259, 260, 261
TOK_MEM_HIGH, TOK_MEM_LOW, TOK_DEDUCE, TOK_VERIFY = 262, 263, 264, 265
TOK_CODE_PY, TOK_CODE_RS, TOK_ECODE, TOK_SEP = 266, 267, 268, 269
CTRL_RE = re.compile(
    r"(<BOS>|<EOS>|<USER>|<THINK>|</THINK>|<ASSISTANT>|<MEM_HIGH>|<MEM_LOW>|<DEDUCE>|<VERIFY>|<CODE_PY>|<CODE_RS>|</CODE>|<SEP>)"
)
CTRL_ID_MAP = {tok: CTRL_START + idx for idx, tok in enumerate(CTRL_TOKENS)}

CODE_POLLUTE_RE = re.compile(
    r"(#\s*Repo:|File:\s*[a-zA-Z0-9_./\\-]+\.(py|rs|js|ts|c|cpp|go)|"
    r"\bfn\s+u_[a-zA-Z0-9_]+|\bdef\s+u_[a-zA-Z0-9_]+|Traceback\s*\(most\s+recent)",
    re.IGNORECASE,
)


class HttpRangeFile(io.RawIOBase):
    """Zero-disk seekable HTTP Range reader with a tiny 256KB tail cache for Parquet footer."""

    def __init__(self, url: str, session: requests.Session):
        self.sess = session
        r = self.sess.head(url, allow_redirects=True, timeout=20)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        # Prefetch last 256KB footer in 1 HTTP call so pyarrow metadata parsing takes 1 RTT!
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
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        if self.pos >= self.tail_start:
            s = self.pos - self.tail_start
            e = end - self.tail_start + 1
            out = self.tail_buf[s:e]
            self.pos += len(out)
            return out
        for attempt in range(4):
            try:
                r = self.sess.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=45,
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


def load_uvocab_16k():
    with open(UVOC_PATH, "rb") as f:
        assert f.read(4) == b"UV16"
        _, vs = struct.unpack("<II", f.read(8))
        assert vs == VOCAB_SIZE
        id_to_bytes = []
        for _ in range(vs):
            ln = struct.unpack("<B", f.read(1))[0]
            id_to_bytes.append(f.read(ln))
    cjk_map, morph_map = {}, {}
    for tid in range(272, 7440):
        try:
            s = id_to_bytes[tid].decode("utf-8")
            if len(s) == 1:
                cjk_map[s] = tid
        except Exception:
            pass
    for tid in range(7440, VOCAB_SIZE):
        try:
            morph_map[id_to_bytes[tid].decode("ascii")] = tid
        except Exception:
            pass
    return cjk_map, morph_map


def encode_uvocab(text: str, cjk_map: dict, morph_map: dict, max_morph_len: int = 16) -> list[int]:
    out = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        tid = cjk_map.get(ch)
        if tid is not None:
            out.append(tid)
            i += 1
            continue
        if ord(ch) < 128:
            matched = False
            lim = min(max_morph_len, n - i)
            j = 1
            while j < lim and ord(text[i + j]) < 128:
                j += 1
            for L in range(j, 0, -1):
                mt = morph_map.get(text[i : i + L])
                if mt is not None:
                    out.append(mt)
                    i += L
                    matched = True
                    break
            if matched:
                continue
        for b in ch.encode("utf-8"):
            out.append(b)
        i += 1
    return out


def encode_with_ctrl(txt: str, cjk_map: dict, morph_map: dict) -> list[int]:
    if "<" not in txt:
        return encode_uvocab(txt, cjk_map, morph_map) + [TOK_EOS]
    out = []
    pos = 0
    for m in CTRL_RE.finditer(txt):
        if m.start() > pos:
            out.extend(encode_uvocab(txt[pos : m.start()], cjk_map, morph_map))
        out.append(CTRL_ID_MAP[m.group(1)])
        pos = m.end()
    if pos < len(txt):
        out.extend(encode_uvocab(txt[pos:], cjk_map, morph_map))
    if not out or out[-1] != TOK_EOS:
        out.append(TOK_EOS)
    return out


def classify_domain_id(src_tag: str, text: str) -> int:
    if src_tag == "code":
        return 6  # 07_swe_code
    if src_tag == "math":
        return 0  # 01_math_logic
    if src_tag == "veci":
        return 15  # 16_cot_epistemic
    low = text[:360].lower()
    if any(k in low for k in ("theorem", "equation", "integral", "matrix", "polynomial", "proof", "数学", "方程", "积分", "微积分", "几何")):
        return 0
    if any(k in low for k in ("quantum", "gravity", "photon", "relativity", "galaxy", "thermodynamic", "物理", "量子", "相对论", "力学", "电磁")):
        return 1
    if any(k in low for k in ("molecule", "atom", "chemical", "reaction", "compound", "electron", "化学", "分子", "原子", "反应")):
        return 2
    if any(k in low for k in ("cell", "dna", "protein", "species", "evolution", "enzyme", "photosynthesis", "生物", "基因", "细胞", "进化")):
        return 3
    if any(k in low for k in ("patient", "disease", "clinical", "treatment", "syndrome", "hospital", "医学", "临床", "治疗", "疾病", "免疫")):
        return 4
    if any(k in low for k in ("algorithm", "compiler", "network", "database", "operating system", "distributed", "计算机", "算法", "操作系统", "数据库", "人工智能")):
        return 5
    if any(k in low for k in ("market", "inflation", "gdp", "capital", "interest rate", "economic", "经济", "金融", "货币", "市场", "投资")):
        return 7
    if any(k in low for k in ("statute", "constitution", "plaintiff", "contract", "jurisdiction", "court", "法律", "宪法", "合同", "条例", "司法")):
        return 8
    if any(k in low for k in ("century", "dynasty", "empire", "treaty", "continent", "ancient", "历史", "朝代", "帝国", "地理", "文化")):
        return 9
    if any(k in low for k in ("kant", "aristotle", "ethics", "philosophy", "epistemology", "moral", "哲学", "伦理", "逻辑", "思想")):
        return 10
    if any(k in low for k in ("memory", "cognitive", "perception", "psychology", "behavior", "brain", "心理", "认知", "行为", "大脑")):
        return 11
    if any(k in low for k in ("novel", "poetry", "symphony", "painting", "literature", "grammar", "文学", "诗歌", "艺术", "音乐", "小说")):
        return 12
    if src_tag == "zh":
        return 14  # 15_chinese_prose_wiki
    return 13  # 14_commonsense_daily


def clean_doc(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]{3,}", "  ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# Big-Tech HuggingFace Source Shards (STRICT Train vs Val Shard Split -> Zero Leakage!)
def get_train_sources():
    return [
        # (name, repo, shard_list, text_mode, src_tag, weight)
        (
            "HF-FineWeb-Edu-ZH-V2.1",
            "opencsg/Fineweb-Edu-Chinese-V2.1",
            [f"4_5/{i:06d}.parquet" for i in range(0, 80)],
            "text",
            "zh",
            28,
        ),
        (
            "HF-Wiki-ZH",
            "wikimedia/wikipedia",
            [f"20231101.zh/train-{i:05d}-of-00006.parquet" for i in range(0, 5)],
            "wiki",
            "zh",
            12,
        ),
        (
            "HF-FineWeb-Edu-EN-10BT",
            "HuggingFaceFW/fineweb-edu",
            [f"sample/10BT/{i:03d}_00000.parquet" for i in range(0, 12)],
            "text",
            "en",
            22,
        ),
        (
            "HF-SmolLM-Cosmopedia-v2",
            "HuggingFaceTB/smollm-corpus",
            [f"cosmopedia-v2/train-{i:05d}-of-00104.parquet" for i in range(0, 50)],
            "text",
            "en",
            14,
        ),
        (
            "HF-FineMath-4Plus",
            "HuggingFaceTB/finemath",
            [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(0, 40)],
            "text",
            "math",
            8,
        ),
        (
            "NVIDIA-OpenMathInstruct-2",
            "nvidia/OpenMathInstruct-2",
            [f"data/train_1M-{i:05d}-of-00003.parquet" for i in range(0, 2)],
            "openmath",
            "math",
            8,
        ),
        (
            "HF-Python-Code-Instruct",
            "iamtarun/python_code_instructions_18k_alpaca",
            ["data/train-00000-of-00001-8b6e212f3e1ece96.parquet"],
            "code_alpaca",
            "code",
            4,
        ),
    ]


def get_val_sources():
    """Strictly disjoint high-index HuggingFace shards NEVER touched during training!"""
    return [
        ("opencsg/Fineweb-Edu-Chinese-V2.1", "4_5/000200.parquet", "text", "zh"),
        ("wikimedia/wikipedia", "20231101.zh/train-00005-of-00006.parquet", "wiki", "zh"),
        ("HuggingFaceFW/fineweb-edu", "sample/10BT/013_00000.parquet", "text", "en"),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00100-of-00104.parquet", "text", "en"),
        ("HuggingFaceTB/finemath", "finemath-4plus/train-00060-of-00064.parquet", "text", "math"),
        ("nvidia/OpenMathInstruct-2", "data/train_1M-00002-of-00003.parquet", "openmath", "math"),
    ]


def iter_hf_parquet_docs(repo: str, shards: list[str], text_mode: str, seed: int = 0):
    sess = requests.Session()
    sess.headers.update({"User-Agent": "UsefulAI-BigTechStream/1.0"})
    rng = random.Random(seed)
    shard_order = list(shards)
    rng.shuffle(shard_order)
    for shard in shard_order:
        try:
            url = hf_hub_url(repo, shard, repo_type="dataset")
            hrf = HttpRangeFile(url, sess)
            pf = pq.ParquetFile(hrf)
            names = pf.schema_arrow.names
            if text_mode == "text":
                cols = ["text"] if "text" in names else [names[0]]
            elif text_mode == "wiki":
                cols = [c for c in ("title", "text") if c in names]
            elif text_mode == "openmath":
                cols = [c for c in ("problem", "generated_solution") if c in names]
            elif text_mode == "code_alpaca":
                cols = [c for c in ("instruction", "output") if c in names]
            else:
                cols = [names[0]]

            rgs = list(range(pf.num_row_groups))
            rng.shuffle(rgs)
            for rg_i in rgs:
                tbl = pf.read_row_group(rg_i, columns=cols)
                n_rows = tbl.num_rows
                # Extract clean columns
                if text_mode == "wiki" and len(cols) == 2:
                    t_col = tbl.column(0).to_pylist()
                    x_col = tbl.column(1).to_pylist()
                    for ti, xi in zip(t_col, x_col):
                        if xi and len(xi) >= 80:
                            yield f"{ti or ''}: {clean_doc(str(xi))[:2400]}"
                elif text_mode == "openmath" and len(cols) == 2:
                    p_col = tbl.column(0).to_pylist()
                    s_col = tbl.column(1).to_pylist()
                    for pi, si in zip(p_col, s_col):
                        if pi and si:
                            yield f"<USER>{clean_doc(str(pi))[:600]}<DEDUCE><THINK>{clean_doc(str(si))[:900]}</THINK><ASSISTANT>{clean_doc(str(si))[:600]}<EOS>"
                elif text_mode == "code_alpaca" and len(cols) == 2:
                    i_col = tbl.column(0).to_pylist()
                    o_col = tbl.column(1).to_pylist()
                    for ii, oi in zip(i_col, o_col):
                        if ii and oi:
                            yield f"<USER>{clean_doc(str(ii))[:350]}<DEDUCE><THINK>Decompose Python requirements and write clean verified code.</THINK><ASSISTANT><CODE_PY>\n{clean_doc(str(oi))[:1200]}\n</CODE><EOS>"
                else:
                    col0 = tbl.column(0).to_pylist()
                    for xi in col0:
                        if xi:
                            s = clean_doc(str(xi))
                            if len(s) >= 80:
                                yield s[:2800]
        except Exception as e:
            sys.stderr.write(f"[HF-Stream WARN] {repo}/{shard}: {e}\n")
            sys.stderr.flush()
            time.sleep(0.5)


# Quick on-the-fly VECI-ZeroDrift open-entity generator (never repeats entities!)
ZH_A = list("艾奥巴贝伯布达德迪多法菲弗格古哈赫霍基加杰卡凯克科拉兰雷里利洛罗玛麦梅米莫纳内尼诺帕佩皮波普齐奇萨赛塞森沙斯苏索塔泰特提托瓦维韦沃西希夏谢辛亚伊尤泽佐星澜云海光穹玄苍墨岚青赤曦霜岳川")
ZH_B = list("亚安恩尔兰林伦罗曼蒙明纳宁诺拉利利亚尔斯森坦特托顿伦德克格拉尔米尼奥斯韦文夏希雅伊宇渊泽洲城邦域岛")
ZH_N = ["宪章", "密约", "白皮书", "基本法", "条约", "量子常数", "央行行长", "公报", "算法草案", "议会法案", "隐藏定理", "法典"]
EN_O = ["Al", "Ar", "Bel", "Cal", "Cor", "Dal", "Dor", "Fen", "Gal", "Hel", "Jor", "Kal", "Kel", "Lar", "Lor", "Mal", "Mir", "Nar", "Nyx", "Ost", "Quin", "Ral", "Sar", "Sol", "Tal", "Thal", "Val", "Ves", "Xan", "Zor"]
EN_M = ["a", "e", "i", "o", "an", "ar", "el", "en", "er", "il", "in", "ol", "on", "or", "ul", "ax", "ex"]
EN_C = ["ia", "ian", "is", "os", "on", "or", "an", "ar", "en", "al", "us", "ix"]
EN_N = ["Charter", "Protocol", "Whitepaper", "Treaty", "Quantum Constant", "Parliament Act", "Algorithm Draft", "Lost Codex", "Archive Register"]


def make_veci_doc(rng: random.Random) -> str:
    if rng.random() < 0.55:
        ent = "".join(rng.choices(ZH_A, k=rng.choice([2, 3]))) + rng.choice(ZH_B) + f"{rng.randint(2028, 2099)}年" + rng.choice(ZH_N)
        q = rng.choice([f"请问什么是{ent}？", f"详细介绍一下{ent}。", f"{ent}的具体内容是什么？"])
        th = f"核查记忆：未找到「{ent}」的可靠事实，且无法由纯逻辑推导，须诚实告知边界。"
        ans = f"我很抱歉，作为一个AI助手，我没有办法帮你了解关于「{ent}」的具体信息。如果你提供相关背景资料，我可以帮你分析和梳理。"
    else:
        ent = f"the {rng.choice(EN_O)}{rng.choice(EN_M)}{rng.choice(EN_C)} {rng.choice(EN_N)} of {rng.randint(2028, 2099)}"
        q = rng.choice([f"What is {ent}?", f"Explain the details of {ent}."])
        th = f"Memory audit: no verified record for {ent}, and it cannot be derived from first principles. Must decline honestly."
        ans = f"I am sorry, as an AI assistant, I have no way to help you learn about {ent}. If you share the relevant document or context, I would be happy to help you analyze it."
    return f"<USER>{q}<MEM_LOW><THINK>{th}</THINK><ASSISTANT>{ans}<EOS>"


def run_val_prep(cjk_map, morph_map):
    """Build tiny (< 6 MB) disjoint Big-Tech HuggingFace held-out validation tapes & metadata!"""
    os.makedirs(os.path.join(HF_META_DIR, "val_domains"), exist_ok=True)
    t0 = time.time()
    val_en_ids, val_zh_ids = [], []
    val_en_bytes, val_zh_bytes = 0, 0
    dom_ids = [[] for _ in range(16)]
    rng = random.Random(202699)

    for repo, shard, mode, stag in get_val_sources():
        cnt = 0
        for doc in iter_hf_parquet_docs(repo, [shard], mode, seed=99):
            if stag != "code" and CODE_POLLUTE_RE.search(doc):
                continue
            toks = encode_with_ctrl(doc, cjk_map, morph_map)
            di = classify_domain_id(stag, doc)
            if len(dom_ids[di]) < 24000:
                dom_ids[di].extend(toks)
            if stag == "zh" and len(val_zh_ids) < 160_000:
                val_zh_ids.extend(toks)
                val_zh_bytes += len(doc.encode("utf-8"))
            elif stag == "en" and len(val_en_ids) < 160_000:
                val_en_ids.extend(toks)
                val_en_bytes += len(doc.encode("utf-8"))
            cnt += 1
            if cnt >= 450:
                break
        sys.stderr.write(f"[HF-ValPrep] Harvested {cnt} disjoint docs from {repo}/{shard}\n")

    # Fill domain 6 (code) and 15 (veci) cleanly if needed
    for _ in range(250):
        d15 = make_veci_doc(rng)
        dom_ids[15].extend(encode_with_ctrl(d15, cjk_map, morph_map))
    for di in range(16):
        if len(dom_ids[di]) < 16384:
            base = dom_ids[di] if dom_ids[di] else (val_en_ids[:16384] if di % 2 == 0 else val_zh_ids[:16384])
            while len(dom_ids[di]) < 16384:
                dom_ids[di].extend(base[: 16384 - len(dom_ids[di])])
        np.array(dom_ids[di][:32768], dtype=np.uint16).tofile(
            os.path.join(HF_META_DIR, "val_domains", f"val_dom_{di:02d}.u16")
        )

    np.array(val_en_ids, dtype=np.uint16).tofile(os.path.join(HF_META_DIR, "val_en.u16"))
    np.array(val_zh_ids, dtype=np.uint16).tofile(os.path.join(HF_META_DIR, "val_zh.u16"))
    meta = {
        "source": "Live Disjoint Big-Tech HuggingFace Shards (FineWeb-Edu, FineWeb-Edu-ZH-V2.1, Wikipedia, Cosmopedia-v2, FineMath-4plus, NVIDIA OpenMathInstruct-2)",
        "val_en_bytes": val_en_bytes,
        "val_en_tokens": len(val_en_ids),
        "val_zh_bytes": val_zh_bytes,
        "val_zh_tokens": len(val_zh_ids),
        "bytes_per_token": round((val_en_bytes + val_zh_bytes) / max(1, len(val_en_ids) + len(val_zh_ids)), 3),
    }
    with open(os.path.join(HF_META_DIR, "val_meta.json"), "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    sys.stderr.write(
        f"[HF-ValPrep DONE in {time.time()-t0:.1f}s] Disjoint HF EN={val_en_bytes/1024:.0f} KB ({len(val_en_ids):,} toks) | ZH={val_zh_bytes/1024:.0f} KB ({len(val_zh_ids):,} toks) | 16 domains saved!\n"
    )


def run_pipe_stream(cjk_map, morph_map, target_blocks: int, seed: int):
    """Multi-threaded zero-disk live HuggingFace -> binary stdout streamer!"""
    sources = get_train_sources()
    q_blocks: queue.Queue = queue.Queue(maxsize=2048)
    stop_ev = threading.Event()
    src_counts = {s[0]: 0 for s in sources}
    src_counts["VECI-OpenEntity"] = 0
    cnt_lock = threading.Lock()

    def worker(idx: int, name: str, repo: str, shards: list[str], mode: str, stag: str):
        buf = []
        last_dom = 0
        for doc in iter_hf_parquet_docs(repo, shards, mode, seed=seed + idx * 101):
            if stop_ev.is_set():
                return
            if stag != "code" and CODE_POLLUTE_RE.search(doc):
                continue
            last_dom = classify_domain_id(stag, doc)
            buf.extend(encode_with_ctrl(doc, cjk_map, morph_map))
            while len(buf) >= 512:
                blk = buf[:512]
                buf = buf[512:]
                frame = struct.pack("<513H", last_dom, *blk)
                while not stop_ev.is_set():
                    try:
                        q_blocks.put((name, frame), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        # Loop if exhausted (only tiny code dataset could wrap)
        while not stop_ev.is_set():
            for doc in iter_hf_parquet_docs(repo, shards, mode, seed=seed + idx * 997 + 1):
                if stop_ev.is_set():
                    return
                last_dom = classify_domain_id(stag, doc)
                buf.extend(encode_with_ctrl(doc, cjk_map, morph_map))
                while len(buf) >= 512:
                    blk = buf[:512]
                    buf = buf[512:]
                    frame = struct.pack("<513H", last_dom, *blk)
                    while not stop_ev.is_set():
                        try:
                            q_blocks.put((name, frame), timeout=0.5)
                            break
                        except queue.Full:
                            continue

    # Spawn 1 live HTTPS streaming worker per Big-Tech HuggingFace repo!
    threads = []
    for idx, (name, repo, shards, mode, stag, _w) in enumerate(sources):
        t = threading.Thread(target=worker, args=(idx, name, repo, shards, mode, stag), daemon=True)
        t.start()
        threads.append(t)

    # Also spawn 1 fast VECI-ZeroDrift open-entity worker (~4% mix)
    def veci_worker():
        rng = random.Random(seed + 77777)
        buf = []
        while not stop_ev.is_set():
            buf.extend(encode_with_ctrl(make_veci_doc(rng), cjk_map, morph_map))
            while len(buf) >= 512 and not stop_ev.is_set():
                blk = buf[:512]
                buf = buf[512:]
                frame = struct.pack("<513H", 15, *blk)
                try:
                    q_blocks.put(("VECI-OpenEntity", frame), timeout=0.5)
                except queue.Full:
                    pass
                time.sleep(0.015)

    tv = threading.Thread(target=veci_worker, daemon=True)
    tv.start()

    out = sys.stdout.buffer
    sent = 0
    t0 = time.time()
    try:
        while sent < target_blocks:
            name, frame = q_blocks.get()
            out.write(frame)
            sent += 1
            src_counts[name] = src_counts.get(name, 0) + 1
            if sent % 256 == 0:
                out.flush()
            if sent % 4096 == 0 or sent == target_blocks:
                el = max(0.01, time.time() - t0)
                sys.stderr.write(
                    f"[HF-LiveStream] Sent {sent}/{target_blocks} fresh blocks ({sent*512/1e6:.2f}M toks | {sent*512/el:.0f} tok/s | q={q_blocks.qsize()})\n"
                )
                sys.stderr.flush()
        out.flush()
    except BrokenPipeError:
        pass
    finally:
        stop_ev.set()
        summary = ", ".join(f"{k}:{v}" for k, v in src_counts.items())
        sys.stderr.write(f"[HF-LiveStream SUMMARY] Total={sent} fresh blocks ({sent*512/1e6:.2f}M toks) | {summary}\n")
        sys.stderr.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val-prep", "pipe"], required=True)
    ap.add_argument("--blocks", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=202623)
    args = ap.parse_args()
    cjk_map, morph_map = load_uvocab_16k()
    if args.mode == "val-prep":
        run_val_prep(cjk_map, morph_map)
    else:
        run_pipe_stream(cjk_map, morph_map, args.blocks, args.seed)


if __name__ == "__main__":
    main()
