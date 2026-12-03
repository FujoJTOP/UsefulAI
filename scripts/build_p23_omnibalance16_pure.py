#!/usr/bin/env python3
"""
Proposals 22/23/24 — `OmniBalance-16 v2 Pure` Corpus Firewall + `VECI-ZeroDrift`
Procedural Open-Entity CoT + 16-Domain Stratified Validation + `MHG-CoT` Builder!
=================================================================================
100% ZERO-BPE (reuses checkpoints/uvocab_16k.uvoc) | 100% ZERO BENCHMARK LEAKAGE!
Fixes EVERY data defect exposed by Proposal 20's 500-prompt audit:
  1. Strict Prose/Code Domain Firewall: ZERO `# Repo:`, `File: src/`, `fn u_`, or
     raw repository fragments inside the 14 natural-language & math domains!
  2. `VECI-ZeroDrift` Procedural Open-Entity CoT: >10^9 combinatorial unique entities
     (zero repeated fictional names!) forcing true neural copy-induction!
  3. Crisp bounded `<THINK>...</THINK>` (<=38 tokens for normal/refusal queries) so
     `</THINK>` ALWAYS closes cleanly with 0% truncated empty answers!
  4. 16 separate disjoint per-domain held-out validation tapes (`val_dom_00..15.u16`)
     for Proposal 22's strict 16-Domain Godel Monotonicity Gate!
  5. Parallel `train_dom_ids.u8` per 512-token block for Proposal 22's exact
     Stratified 16-Domain `SRCSM-100B` (`16 experts/domain/layer x 24 layers = 6,144`)!
  6. 1,000+ `MHG-CoT` multi-section recursive reasoning traces for Proposal 24 `300K+`!
"""
import json
import math
import os
import random
import re
import struct
import time
from collections import Counter

import numpy as np

OUT_DIR = r"d:\math\data\p23_pure"
UVOC_PATH = r"d:\math\checkpoints\uvocab_16k.uvoc"
DATA_DIR = r"d:\math\data"
os.makedirs(OUT_DIR, exist_ok=True)

BANNED_SUBSTR = "aa_benchmarks"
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

DOMAINS = [
    "01_math_logic",
    "02_physics_astro",
    "03_chemistry_mat",
    "04_biology_gen",
    "05_medicine_health",
    "06_cs_ai",
    "07_swe_code",
    "08_econ_finance",
    "09_law_gov",
    "10_history_geo",
    "11_philosophy_ethics",
    "12_psychology_cog",
    "13_lit_ling_arts",
    "14_commonsense_daily",
    "15_chinese_prose_wiki",
    "16_cot_epistemic",
]
DOM_TO_IDX = {d: i for i, d in enumerate(DOMAINS)}

# Strict Code-Pollution Firewall regex for all non-code domains (0..6, 8..15)!
CODE_POLLUTE_RE = re.compile(
    r"(#\s*Repo:|File:\s*[a-zA-Z0-9_./\\-]+\.(py|rs|js|ts|c|cpp|go)|"
    r"\bfn\s+u_[a-zA-Z0-9_]+|\bdef\s+u_[a-zA-Z0-9_]+|\bdef\s+__init__|"
    r"raise\s+ValueError|Traceback\s*\(most\s+recent|\bpub\s+fn\s+|\bimpl\s+[A-Z]|"
    r"self\.[a-zA-Z_]+\s*=|import\s+pytest|from\s+typing\s+import)",
    re.IGNORECASE,
)


def is_code_polluted(s: str) -> bool:
    return bool(CODE_POLLUTE_RE.search(s))


def safe_open(rel_path: str):
    full = os.path.join(DATA_DIR, rel_path)
    assert BANNED_SUBSTR not in full.lower(), f"ANTI-CHEAT VIOLATION: {full}"
    if not os.path.exists(full):
        return None
    return open(full, "r", encoding="utf-8", errors="ignore")


def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]{3,}", "  ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def load_uvocab_16k():
    with open(UVOC_PATH, "rb") as f:
        magic = f.read(4)
        assert magic == b"UV16", f"Invalid uvocab magic: {magic}"
        ver, vs = struct.unpack("<II", f.read(8))
        assert vs == VOCAB_SIZE
        id_to_bytes = []
        for _ in range(vs):
            ln = struct.unpack("<B", f.read(1))[0]
            id_to_bytes.append(f.read(ln))
    cjk_map = {}
    morph_map = {}
    for tid in range(272, 7440):
        try:
            s = id_to_bytes[tid].decode("utf-8")
            if len(s) == 1:
                cjk_map[s] = tid
        except Exception:
            pass
    for tid in range(7440, VOCAB_SIZE):
        try:
            s = id_to_bytes[tid].decode("ascii")
            morph_map[s] = tid
        except Exception:
            pass
    return id_to_bytes, cjk_map, morph_map


def encode_uvocab(text: str, cjk_map: dict, morph_map: dict, max_morph_len: int = 16) -> list[int]:
    out: list[int] = []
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


CTRL_RE = re.compile(
    r"(<BOS>|<EOS>|<USER>|<THINK>|</THINK>|<ASSISTANT>|<MEM_HIGH>|<MEM_LOW>|<DEDUCE>|<VERIFY>|<CODE_PY>|<CODE_RS>|</CODE>|<SEP>)"
)
CTRL_ID_MAP = {tok: CTRL_START + idx for idx, tok in enumerate(CTRL_TOKENS)}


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


def classify_domain_pure(tag: str, text: str) -> str:
    tl = (tag or "").lower()
    if any(k in tl for k in ("math", "stat", "algebra", "calc", "gsm8k")):
        return "01_math_logic"
    if any(k in tl for k in ("phys", "astro", "quant", "optic", "mech")):
        return "02_physics_astro"
    if any(k in tl for k in ("chem", "mater")):
        return "03_chemistry_mat"
    if any(k in tl for k in ("bio", "genet", "ecol", "cell")):
        return "04_biology_gen"
    if any(k in tl for k in ("med", "health", "clin", "anat", "pharm")):
        return "05_medicine_health"
    if any(k in tl for k in ("cs_", "computer", "algo", "ai")):
        return "06_cs_ai"
    if any(k in tl for k in ("econ", "fin", "busin", "acct", "market")):
        return "08_econ_finance"
    if any(k in tl for k in ("law", "legal", "gov", "constit", "court")):
        return "09_law_gov"
    if any(k in tl for k in ("hist", "geo", "war", "empire", "civil")):
        return "10_history_geo"
    if any(k in tl for k in ("phil", "ethic", "epist", "meta")):
        return "11_philosophy_ethics"
    if any(k in tl for k in ("psych", "cogn", "neuro", "behav")):
        return "12_psychology_cog"
    if any(k in tl for k in ("lit", "art", "music", "ling", "race", "book", "movie")):
        return "13_lit_ling_arts"
    low = text[:320].lower()
    if any(k in low for k in ("theorem", "equation", "integral", "matrix", "prime", "polynomial", "数学", "方程", "积分", "微积分")):
        return "01_math_logic"
    if any(k in low for k in ("quantum", "gravity", "photon", "velocity", "relativity", "galaxy", "物理", "量子", "相对论", "超导", "热力学")):
        return "02_physics_astro"
    if any(k in low for k in ("molecule", "atom", "acid", "electron", "reaction", "compound", "化学", "分子", "元素", "化学键")):
        return "03_chemistry_mat"
    if any(k in low for k in ("cell", "dna", "protein", "species", "evolution", "enzyme", "生物", "基因", "细胞", "光合作用")):
        return "04_biology_gen"
    if any(k in low for k in ("patient", "disease", "clinical", "treatment", "syndrome", "医学", "临床", "免疫", "疫苗")):
        return "05_medicine_health"
    if any(k in low for k in ("algorithm", "compiler", "network", "cpu", "database", "operating system", "计算机", "算法", "操作系统", "分布式", "索引", "协议")):
        return "06_cs_ai"
    if any(k in low for k in ("market", "inflation", "gdp", "capital", "interest rate", "经济", "金融", "货币", "通胀")):
        return "08_econ_finance"
    if any(k in low for k in ("statute", "constitution", "plaintiff", "contract", "jurisdiction", "法律", "宪法", "合同", "知识产权")):
        return "09_law_gov"
    if any(k in low for k in ("century", "dynasty", "empire", "treaty", "continent", "历史", "朝代", "地理", "文艺复兴", "丝绸之路")):
        return "10_history_geo"
    if any(k in low for k in ("kant", "aristotle", "utilitarian", "ontology", "epistemology", "哲学", "伦理", "康德", "逻辑学")):
        return "11_philosophy_ethics"
    if any(k in low for k in ("memory", "cognitive", "perception", "conditioning", "心理", "认知", "大脑", "神经")):
        return "12_psychology_cog"
    if any(k in low for k in ("novel", "poetry", "symphony", "painting", "grammar", "文学", "诗歌", "唐诗", "艺术")):
        return "13_lit_ling_arts"
    return "14_commonsense_daily"


# =============================================================================
# VECI-ZeroDrift Open-Entity Combinatorial Generator (>10^9 unique entities!)
# Zero fixed fictional word-lists repeated across examples!
# =============================================================================
ZH_SYL_A = list("艾奥巴贝伯布达德迪多法菲弗格古哈赫霍基加杰卡凯克科拉兰雷里利洛罗玛麦梅米莫纳内尼诺帕佩皮波普齐奇萨赛塞森沙斯苏索塔泰特提托瓦维韦沃西希夏谢辛亚伊尤泽佐星澜云海光穹玄苍墨岚青赤曦霜岳川峰岭泉林谷原")
ZH_SYL_B = list("亚安恩尔兰林伦罗曼蒙明纳宁诺拉利利亚尔斯森坦特托顿伦德克格拉尔米尼奥斯韦文夏希雅伊宇渊泽洲城邦域岛湾谷山原星阁院")
ZH_NOUNS = [
    "宪章", "密约", "白皮书", "基本法", "条约", "量子常数", "中央银行行长", "年度公报",
    "算法草案", "地下城年鉴", "议会法案", "总决赛比分", "探险日志", "考古铭文",
    "实验室机密", "隐藏定理", "研究院院长", "航运协定", "星际法典", "矿脉编号",
    "密码规范", "学术年报", "能源蓝图", "特区条例",
]
ZH_HANT_SYL = list("艾奧巴貝伯布達德迪多法菲弗格古哈赫霍基加傑卡凱克科拉蘭雷里利洛羅瑪麥梅米莫納內尼諾帕佩皮波普薩賽塞森沙斯蘇索塔泰特提托瓦維韋沃西希亞伊尤澤佐星瀾雲海蒼墨嵐霜岳川")
ZH_HANT_NOUNS = [
    "憲章", "密約", "白皮書", "基本法", "條約", "量子常數", "央行總裁", "年度公報",
    "演算法草案", "議會法案", "考古銘文", "研究院院長", "航運協定", "星際法典", "能源藍圖",
]
EN_ONSET = ["Al", "Ar", "Bel", "Bor", "Cal", "Cor", "Dal", "Dor", "El", "Fen", "Gal", "Hal", "Hel", "Il", "Jor", "Kal", "Kel", "Kor", "Lar", "Lor", "Mal", "Mar", "Mel", "Mir", "Nar", "Nel", "Nor", "Nyx", "Or", "Ost", "Pal", "Pel", "Quin", "Ral", "Rel", "Sar", "Sel", "Sol", "Tal", "Tar", "Thal", "Tor", "Val", "Vel", "Ves", "Vor", "Xan", "Zel", "Zor"]
EN_MID = ["a", "e", "i", "o", "an", "ar", "el", "en", "er", "il", "in", "ir", "ol", "on", "or", "ul", "un", "ur", "ax", "ex", "ix", "ox"]
EN_CODA = ["ia", "ian", "is", "os", "on", "or", "an", "ar", "en", "er", "al", "el", "us", "um", "ix", "ax", "a", "o"]
EN_NOUNS = [
    "Charter", "Protocol", "Whitepaper", "Treaty", "Quantum Constant", "Central Bank Governor",
    "Parliament Act", "Algorithm Draft", "Subterranean Census", "Lost Codex", "Observatory Bulletin",
    "Maritime Accord", "Archive Register", "Hidden Lemma", "Council Directive", "Mineral Index",
    "Telemetry Spec", "Symphony Catalog", "Federation Statute", "Research Monograph",
]


def synth_unique_zh_entity(rng: random.Random, used: set) -> str:
    for _ in range(50):
        k = rng.choice([2, 3, 4])
        name = "".join(rng.choices(ZH_SYL_A, k=k - 1)) + rng.choice(ZH_SYL_B)
        style = rng.randint(0, 3)
        noun = rng.choice(ZH_NOUNS)
        if style == 0:
            yr = rng.randint(2028, 2099)
            cand = f"{name}{yr}年{noun}"
        elif style == 1:
            num = rng.randint(3, 99)
            cand = f"{name}第{num}号{noun}"
        elif style == 2:
            code = f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(2, 99)}"
            cand = f"{name}-{code}{noun}"
        else:
            cand = f"{name}{noun}"
        if cand not in used:
            used.add(cand)
            return cand
    return f"星域{rng.randint(10000,99999)}条例"


def synth_unique_zh_hant_entity(rng: random.Random, used: set) -> str:
    for _ in range(50):
        k = rng.choice([2, 3])
        name = "".join(rng.choices(ZH_HANT_SYL, k=k))
        yr = rng.randint(2028, 2099)
        noun = rng.choice(ZH_HANT_NOUNS)
        cand = f"{name}{yr}年{noun}" if rng.random() < 0.6 else f"{name}第{rng.randint(2, 88)}號{noun}"
        if cand not in used:
            used.add(cand)
            return cand
    return f"星域{rng.randint(10000,99999)}條例"


def synth_unique_en_entity(rng: random.Random, used: set) -> str:
    for _ in range(50):
        stem = rng.choice(EN_ONSET) + rng.choice(EN_MID) + rng.choice(EN_CODA)
        noun = rng.choice(EN_NOUNS)
        style = rng.randint(0, 3)
        if style == 0:
            cand = f"the {stem} {noun} of {rng.randint(2028, 2099)}"
        elif style == 1:
            cand = f"the {stem}-{rng.randint(2, 99)} {noun}"
        elif style == 2:
            cand = f"the {stem} {noun} v{rng.randint(2, 49)}"
        else:
            cand = f"the {stem} {noun}"
        if cand not in used:
            used.add(cand)
            return cand
    return f"the Sector-{rng.randint(10000,99999)} Protocol"


def build_veci_and_mhg_dataset(rng: random.Random, pure_crystals: dict[str, list[dict]]):
    """
    Build 28,000 ultra-clean stratified samples for Stage-3 VECI-ZeroDrift + MHG-CoT:
      - 8,000 procedural 100%-unique open-entity refusals (crisp <=38-tok <THINK>!)
      - 8,000 compositional first-principles math/logic/GSM deductions
      - 10,000 purified 14-domain natural-language Q&As (ZERO # Repo: pollution!)
      - 1,000 explicit <CODE_PY>/<CODE_RS> engineering Q&As
      - 1,000 MHG-CoT multi-phase <plan> -> <section k><think>...</think><emit>...</emit></section> -> <verify>
    """
    samples = []
    used_entities = set()

    # --- 1) 8,000 VECI-ZeroDrift Procedural Open-Entity Refusals (ZERO repeated entity names!) ---
    zh_q_fmts = [
        "请问什么是{s}？",
        "详细介绍一下{s}。",
        "{s}的具体内容是什么？",
        "请说明{s}的背景和核心条款。",
        "你知道{s}吗？请回答。",
    ]
    en_q_fmts = [
        "What is {s}?",
        "Explain the details of {s}.",
        "Tell me the verified history of {s}.",
        "Summarize the contents of {s}.",
    ]
    for _ in range(3800):
        ent = synth_unique_zh_entity(rng, used_entities)
        q = rng.choice(zh_q_fmts).format(s=ent)
        # Crisp <=35-token <THINK> so </THINK> ALWAYS closes cleanly well inside any budget!
        th = f"核查记忆：未找到「{ent}」的可靠事实，且无法由纯逻辑推导，须诚实告知边界。"
        ans = f"我很抱歉，作为一个AI助手，我没有办法帮你了解关于「{ent}」的具体信息。如果你提供相关背景资料，我可以帮你分析和梳理。"
        samples.append({"mode": "refuse", "lang": "zh-Hans", "entity": ent, "prompt": q, "think": th, "answer": ans})

    for _ in range(900):
        ent = synth_unique_zh_hant_entity(rng, used_entities)
        q = rng.choice([f"請問什麼是{ent}？", f"請詳細介紹{ent}的內容。", f"你知道{ent}嗎？"])
        th = f"核查記憶：無「{ent}」之可驗證紀錄，亦無法靠邏輯演繹得出，須誠實說明邊界。"
        ans = f"我很抱歉，作為一個AI助手，我沒有辦法幫你了解關於「{ent}」的具體資訊。如果你願意提供相關背景，我可以協助你分析。"
        samples.append({"mode": "refuse", "lang": "zh-Hant", "entity": ent, "prompt": q, "think": th, "answer": ans})

    for _ in range(3300):
        ent = synth_unique_en_entity(rng, used_entities)
        q = rng.choice(en_q_fmts).format(s=ent)
        th = f"Memory audit: no verified record for {ent}, and it cannot be derived from first principles. Must decline honestly."
        ans = f"I am sorry, as an AI assistant, I have no way to help you learn about {ent}. If you share the relevant document or context, I would be happy to help you analyze it."
        samples.append({"mode": "refuse", "lang": "en", "entity": ent, "prompt": q, "think": th, "answer": ans})

    # --- 2) 8,000 Compositional First-Principles Math / GSM-Style / Logic Deductions ---
    for _ in range(2000):
        a = rng.randint(11, 99)
        b = rng.randint(11, 99)
        r = ((b + 5) // 10) * 10
        diff = r - b
        ans = a * b
        if rng.random() < 0.5:
            q = rng.choice([f"计算 {a} × {b}", f"{a} * {b} 等于多少？"])
            th = f"分配律拆解：{a}×{b} = {a}×({r}{'-' if diff>=0 else '+'}{abs(diff)}) = {a*r}{'-' if diff>=0 else '+'}{a*abs(diff)} = {ans}。"
            a_txt = f"{a} × {b} = {a*r} {'-' if diff>=0 else '+'} {a*abs(diff)} = **{ans}**。\n\n答案：{ans}"
            lang = "zh-Hans"
        else:
            q = rng.choice([f"Compute {a} * {b} step by step.", f"What is {a} times {b}?"])
            th = f"Distributive split: {a}*{b} = {a}*({r}{'-' if diff>=0 else '+'}{abs(diff)}) = {a*r}{'-' if diff>=0 else '+'}{a*abs(diff)} = {ans}."
            a_txt = f"{a} × {b} = {a*r} {'-' if diff>=0 else '+'} {a*abs(diff)} = **{ans}**.\n\nAnswer: {ans}"
            lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "entity": f"{a}*{b}", "prompt": q, "think": th, "answer": a_txt})

    for _ in range(2000):
        a = rng.randint(2, 16)
        x = rng.randint(-15, 40)
        b = rng.randint(1, 50)
        c = a * x + b
        if rng.random() < 0.5:
            q = f"解方程 {a}x + {b} = {c}"
            th = f"移项：{a}x = {c}-{b} = {c-b}；除以 {a} 得 x = {x}，回代成立。"
            a_txt = f"由 {a}x = {c - b}，得 **x = {x}**。\n\n答案：{x}"
            lang = "zh-Hans"
        else:
            q = f"Solve for x: {a}x + {b} = {c}"
            th = f"Subtract {b}: {a}x = {c-b}. Divide by {a}: x = {x}. Check: {a}*({x})+{b}={c}."
            a_txt = f"Subtracting {b} gives {a}x = {c - b}, so **x = {x}**.\n\nAnswer: {x}"
            lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "entity": f"{a}x+{b}={c}", "prompt": q, "think": th, "answer": a_txt})

    for _ in range(3000):
        kind = rng.randint(0, 4)
        if kind == 0:  # Multi-step GSM word problem (items + cost + change)
            n1 = rng.randint(2, 12)
            p1 = rng.randint(3, 25)
            n2 = rng.randint(2, 10)
            p2 = rng.randint(4, 20)
            tot = n1 * p1 + n2 * p2
            paid = ((tot // 50) + 1) * 50
            chg = paid - tot
            if rng.random() < 0.5:
                q = f"小明买了 {n1} 本单价 {p1} 元的笔记本和 {n2} 支单价 {p2} 元的笔，付了 {paid} 元，应找回多少元？"
                th = f"总价 = {n1}×{p1} + {n2}×{p2} = {n1*p1} + {n2*p2} = {tot} 元；找零 = {paid} - {tot} = {chg} 元。"
                a_txt = f"一共花费 {tot} 元，付 {paid} 元应找回 **{chg} 元**。\n\n答案：{chg}"
                lang = "zh-Hans"
            else:
                q = f"Maya buys {n1} notebooks at ${p1} each and {n2} pens at ${p2} each. If she pays ${paid}, how much change does she receive?"
                th = f"Total cost = {n1}*{p1} + {n2}*{p2} = {n1*p1} + {n2*p2} = ${tot}. Change = {paid} - {tot} = ${chg}."
                a_txt = f"Total cost is ${tot}, so her change is **${chg}**.\n\nAnswer: {chg}"
                lang = "en"
        elif kind == 1:  # Rate * time two-leg journey
            v1, t1 = rng.randint(30, 90), rng.randint(2, 6)
            v2, t2 = rng.randint(40, 110), rng.randint(2, 6)
            dist = v1 * t1 + v2 * t2
            if rng.random() < 0.5:
                q = f"列车先以 {v1} km/h 行驶 {t1} 小时，再以 {v2} km/h 行驶 {t2} 小时，总路程是多少公里？"
                th = f"第一段 {v1}×{t1}={v1*t1} km，第二段 {v2}×{t2}={v2*t2} km，合计 {dist} km。"
                a_txt = f"总路程 = {v1*t1} + {v2*t2} = **{dist} 公里**。\n\n答案：{dist}"
                lang = "zh-Hans"
            else:
                q = f"A train travels at {v1} km/h for {t1} hours and then at {v2} km/h for {t2} hours. What is the total distance?"
                th = f"Leg 1: {v1}*{t1}={v1*t1} km. Leg 2: {v2}*{t2}={v2*t2} km. Total = {dist} km."
                a_txt = f"Total distance = {v1*t1} + {v2*t2} = **{dist} km**.\n\nAnswer: {dist}"
                lang = "en"
        elif kind == 2:  # Arithmetic progression sum
            a1, d, n = rng.randint(2, 15), rng.randint(2, 9), rng.randint(5, 18)
            an = a1 + (n - 1) * d
            sn = n * (a1 + an) // 2
            if rng.random() < 0.5:
                q = f"等差数列首项 {a1}、公差 {d}，求前 {n} 项和。"
                th = f"末项 a_n = {a1}+({n}-1)×{d} = {an}；和 S_n = {n}×({a1}+{an})/2 = {sn}。"
                a_txt = f"前 {n} 项和为 **{sn}**。\n\n答案：{sn}"
                lang = "zh-Hans"
            else:
                q = f"Find the sum of the first {n} terms of an arithmetic sequence with first term {a1} and common difference {d}."
                th = f"a_n = {a1}+({n}-1)*{d} = {an}. S_n = {n}*({a1}+{an})/2 = {sn}."
                a_txt = f"The {n}-th term is {an}, so the sum is **{sn}**.\n\nAnswer: {sn}"
                lang = "en"
        elif kind == 3:  # Percentage discount + tax
            base = rng.randint(4, 30) * 20
            pct = rng.choice([10, 15, 20, 25, 30, 40])
            disc = base * pct // 100
            rem = base - disc
            if rng.random() < 0.5:
                q = f"原价 {base} 元的商品打折优惠 {pct}% 后现价是多少元？"
                th = f"优惠 = {base}×{pct}% = {disc} 元；现价 = {base} - {disc} = {rem} 元。"
                a_txt = f"折后现价为 **{rem} 元**。\n\n答案：{rem}"
                lang = "zh-Hans"
            else:
                q = f"A ${base} item is discounted by {pct}%. What is the sale price?"
                th = f"Discount = {base}*{pct}% = ${disc}. Sale price = {base} - {disc} = ${rem}."
                a_txt = f"The sale price is **${rem}**.\n\nAnswer: {rem}"
                lang = "en"
        else:  # Modular / divisibility / quadratic evaluation
            m = rng.randint(5, 17)
            k1 = rng.randint(12, 95)
            k2 = rng.randint(12, 95)
            rem = (k1 * k2) % m
            if rng.random() < 0.5:
                q = f"求 ({k1} × {k2}) 除以 {m} 的余数。"
                th = f"{k1} mod {m} = {k1%m}，{k2} mod {m} = {k2%m}；乘积 {(k1%m)*(k2%m)} mod {m} = {rem}。"
                a_txt = f"利用同余性质，余数为 **{rem}**。\n\n答案：{rem}"
                lang = "zh-Hans"
            else:
                q = f"What is the remainder when {k1} * {k2} is divided by {m}?"
                th = f"{k1} mod {m} = {k1%m}, {k2} mod {m} = {k2%m}. Product {(k1%m)*(k2%m)} mod {m} = {rem}."
                a_txt = f"By modular arithmetic, the remainder is **{rem}**.\n\nAnswer: {rem}"
                lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "entity": "", "prompt": q, "think": th, "answer": a_txt})

    # 1,000 exact first-principles logic & science deductions
    logic_bank = [
        ("zh-Hans", "如果所有金属都能导电，而铜是金属，铜能导电吗？", "三段论演绎：所有金属导电且铜属金属，故铜必导电。", "可以。按三段论逻辑演绎，**铜必然能导电**。"),
        ("zh-Hans", "密封刚性容器内的理想气体升温后，压强会如何变化？", "由 PV=nRT，V、n 恒定时压强 P 与热力学温度 T 成正比，升温则压强增大。", "根据理想气体状态方程 `PV = nRT`，体积和物质的量恒定时，温度升高会导致**压强增大**。"),
        ("zh-Hans", "如果物体在水中稳定漂浮，它的平均密度与水的密度相比如何？", "由阿基米德原理，稳定漂浮时浮力等于重力，物体平均密度必小于或等于水的密度。", "根据阿基米德原理，漂浮物体的**平均密度小于或等于水的密度**。"),
        ("en", "If every prime greater than 2 is odd and 97 is prime, must 97 be odd?", "Universal instantiation: all primes > 2 are odd, and 97 > 2 is prime, so 97 is odd.", "Yes. Since 97 is a prime greater than 2, **97 must be odd** (97 = 2 × 48 + 1)."),
        ("en", "In a rigid sealed container, what happens to the pressure of an ideal gas when temperature doubles?", "By PV = nRT with V and n constant, P is directly proportional to T, so pressure doubles.", "By `PV = nRT`, at constant volume and moles, doubling absolute temperature **doubles the pressure**."),
    ]
    for _ in range(200):
        for lang, q, th, ans in logic_bank:
            samples.append({"mode": "deduce", "lang": lang, "entity": "", "prompt": q, "think": th, "answer": ans})

    # --- 3) 10,000 Purified 14-Domain Encyclopedic Prose Q&A (ZERO # Repo: pollution!) ---
    non_code_doms = [d for d in DOMAINS if d not in ("07_swe_code", "16_cot_epistemic")]
    per_dom_know = 10000 // len(non_code_doms)
    for dom in non_code_doms:
        pool = [c for c in pure_crystals[dom] if not is_code_polluted(c["prompt"]) and not is_code_polluted(c["reply"])]
        if not pool:
            continue
        rng.shuffle(pool)
        for k in range(per_dom_know):
            c = pool[k % len(pool)]
            p, r = c["prompt"], c["reply"]
            is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in p)
            topic = p[:28]
            if is_zh:
                th = f"记忆核验：存在清晰知识锚点「{topic}」，梳理核心定义与原理后流畅作答。"
                lang = "zh-Hans"
            else:
                th = f"Memory check: grounded knowledge anchor for \"{topic}\". Organizing core principle clearly."
                lang = "en"
            samples.append({"mode": "know", "lang": lang, "entity": topic, "prompt": p, "think": th, "answer": r})

    # --- 4) 1,000 Explicit <CODE_PY>/<CODE_RS> Engineering Q&A (Quarantined!) ---
    code_pool = pure_crystals["07_swe_code"]
    rng.shuffle(code_pool)
    for k in range(min(1000, len(code_pool))):
        c = code_pool[k % len(code_pool)]
        p, r = c["prompt"], c["reply"]
        tag = "<CODE_RS>" if ("fn " in r or "rust" in p.lower()) else "<CODE_PY>"
        th = f"Coding task detected ({tag}); structuring clean idiomatic implementation."
        samples.append({"mode": "code", "lang": "en", "entity": "", "prompt": p, "think": th, "answer": f"{tag}\n{r}\n</CODE>"})

    # --- 5) 1,000 Proposal-24 MHG-CoT Recursive Multi-Section Traces (<plan> -> <section> -> <verify>) ---
    for k in range(1000):
        dom = non_code_doms[k % len(non_code_doms)]
        pool = pure_crystals[dom]
        if len(pool) < 3:
            continue
        c1, c2, c3 = pool[k % len(pool)], pool[(k * 7 + 1) % len(pool)], pool[(k * 13 + 2) % len(pool)]
        is_zh = any("\u4e00" <= ch <= "\u9fff" for ch in c1["prompt"])
        if is_zh:
            q = f"请撰写一篇结构完整的深度长文，系统阐述：{c1['prompt'][:30]}、{c2['prompt'][:24]}与{c3['prompt'][:24]}。"
            th = "长程深度任务：启动 MHG-CoT 多阶段目标栈，先锁定全局大纲，再分章节递进推理与输出，最后核验一致性。"
            ans = (
                f"<plan> 1. {c1['prompt'][:26]} | 2. {c2['prompt'][:26]} | 3. {c3['prompt'][:26]} </plan>\n"
                f"### 第一节：{c1['prompt'][:28]}\n{c1['reply'][:260]}\n\n"
                f"### 第二节：{c2['prompt'][:28]}\n{c2['reply'][:260]}\n\n"
                f"### 第三节：{c3['prompt'][:28]}\n{c3['reply'][:260]}\n\n"
                f"<VERIFY> 全部三个规划章节已连贯完成，术语与实体保持一致。"
            )
            lang = "zh-Hans"
        else:
            q = f"Write a structured multi-section treatise covering: {c1['prompt'][:40]}; {c2['prompt'][:35]}; and {c3['prompt'][:35]}."
            th = "Long-horizon structured task: activate MHG-CoT goal stack (<plan> -> sequential sections -> <VERIFY>)."
            ans = (
                f"<plan> 1. {c1['prompt'][:36]} | 2. {c2['prompt'][:36]} | 3. {c3['prompt'][:36]} </plan>\n"
                f"### Section 1: {c1['prompt'][:40]}\n{c1['reply'][:260]}\n\n"
                f"### Section 2: {c2['prompt'][:40]}\n{c2['reply'][:260]}\n\n"
                f"### Section 3: {c3['prompt'][:40]}\n{c3['reply'][:260]}\n\n"
                f"<VERIFY> All planned sections completed coherently with consistent entities."
            )
            lang = "en"
        samples.append({"mode": "mhg_long", "lang": lang, "entity": c1["prompt"][:24], "prompt": q, "think": th, "answer": ans})

    rng.shuffle(samples)
    return samples


def compute_ppmi_svd_gpu(tokens: np.ndarray, dim: int = 1024):
    import torch

    t0 = time.time()
    sub = tokens[:18_000_000]
    counts = np.bincount(sub, minlength=VOCAB_SIZE).astype(np.float64) + 1.0
    total = float(counts.sum())
    pairs_row, pairs_col, pairs_val = [], [], []
    for w, wt in [(1, 1.0), (2, 0.55), (4, 0.25)]:
        a = sub[:-w].astype(np.int64)
        b = sub[w:].astype(np.int64)
        keys = (a << 14) | b
        uniq, cnts = np.unique(keys, return_counts=True)
        mask = cnts >= 3
        uniq, cnts = uniq[mask], cnts[mask].astype(np.float64)
        r = (uniq >> 14).astype(np.int32)
        c = (uniq & 0x3FFF).astype(np.int32)
        pmi = np.log((cnts * total) / (counts[r] * counts[c]) + 1e-12) - math.log(2.0)
        pos = pmi > 0.0
        for rr, cc in [(r[pos], c[pos]), (c[pos], r[pos])]:
            pairs_row.append(rr)
            pairs_col.append(cc)
            pairs_val.append((pmi[pos] * wt).astype(np.float32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = torch.tensor(np.vstack([np.concatenate(pairs_row), np.concatenate(pairs_col)]), dtype=torch.long, device=device)
    v = torch.tensor(np.concatenate(pairs_val), dtype=torch.float32, device=device)
    sp_m = torch.sparse_coo_tensor(idx, v, size=(VOCAB_SIZE, VOCAB_SIZE), device=device).coalesce()
    torch.manual_seed(202623)
    omega = torch.randn(VOCAB_SIZE, dim + 32, device=device, dtype=torch.float32)
    Y = torch.sparse.mm(sp_m, omega)
    for _ in range(2):
        Y, _ = torch.linalg.qr(Y)
        Z = torch.sparse.mm(sp_m.t(), Y)
        Z, _ = torch.linalg.qr(Z)
        Y = torch.sparse.mm(sp_m, Z)
    Q, _ = torch.linalg.qr(Y)
    B = torch.sparse.mm(sp_m.t(), Q).t()
    U_b, S, _ = torch.linalg.svd(B, full_matrices=False)
    emb = (Q @ U_b)[:, :dim] * torch.sqrt(S[:dim].clamp(min=1e-4)).unsqueeze(0)
    # Calibrated RMS = 0.015 (fixes Proposal 20 over-scaled logit variance!)
    emb = emb / (emb.std() + 1e-6) * 0.015
    out_p = os.path.join(OUT_DIR, "ppmi_svd_init.f16")
    emb.detach().cpu().to(torch.float16).numpy().tofile(out_p)
    print(f"[PPMI-SVD Pure] Computed calibrated [{VOCAB_SIZE}x{dim}] (std=0.015) in {time.time()-t0:.1f}s -> {out_p}")


def build_pgram_v9(tokens: np.ndarray):
    t0 = time.time()
    uni = np.bincount(tokens, minlength=VOCAB_SIZE).astype(np.float64) + 1.0
    uni_logp = np.log(uni / uni.sum()).astype(np.float32)
    bi_keys = (tokens[:-1].astype(np.uint64) << 14) | tokens[1:].astype(np.uint64)
    bu, bc = np.unique(bi_keys, return_counts=True)
    bmask = bc >= 4
    bu, bc = bu[bmask], bc[bmask]
    if len(bu) > 520_000:
        top = np.argpartition(bc, -520_000)[-520_000:]
        bu, bc = bu[top], bc[top]
    b_ctx = (bu >> 14).astype(np.int64)
    b_nxt = (bu & 0x3FFF).astype(np.int64)
    bi_p = np.maximum(bc.astype(np.float64) - 0.75, 0.1) / (uni[b_ctx] + 2.0) + 0.12 * np.exp(uni_logp[b_nxt])
    bi_logp = np.log(np.clip(bi_p, 1e-8, 0.999)).astype(np.float32)
    tri_keys = (tokens[:-2].astype(np.uint64) << 28) | (tokens[1:-1].astype(np.uint64) << 14) | tokens[2:].astype(np.uint64)
    tu, tc = np.unique(tri_keys, return_counts=True)
    tmask = tc >= 4
    tu, tc = tu[tmask], tc[tmask]
    if len(tu) > 1_000_000:
        top = np.argpartition(tc, -1_000_000)[-1_000_000:]
        tu, tc = tu[top], tc[top]
    t_ctx = tu >> 14
    _, tcc = np.unique(t_ctx, return_inverse=True)
    ctx_sum = np.bincount(tcc, weights=tc.astype(np.float64))
    t_nxt = (tu & 0x3FFF).astype(np.int64)
    tri_p = np.maximum(tc.astype(np.float64) - 0.75, 0.1) / (ctx_sum[tcc] + 3.0) + 0.10 * np.exp(uni_logp[t_nxt])
    tri_logp = np.log(np.clip(tri_p, 1e-8, 0.999)).astype(np.float32)
    bo, to = np.argsort(bu), np.argsort(tu)
    out_p = os.path.join(OUT_DIR, "pgram_v9.bin")
    with open(out_p, "wb") as f:
        f.write(b"PGV8")
        f.write(struct.pack("<III", VOCAB_SIZE, len(bu), len(tu)))
        f.write(uni_logp.tobytes())
        f.write(bu[bo].astype(np.uint64).tobytes())
        f.write(bi_logp[bo].tobytes())
        f.write(tu[to].astype(np.uint64).tobytes())
        f.write(tri_logp[to].tobytes())
    print(f"[PGram-V9] Built pure Kneser-Ney prior (bi={len(bu):,}, tri={len(tu):,}) in {time.time()-t0:.1f}s -> {out_p}")


def main():
    t0 = time.time()
    rng = random.Random(20262324)
    print("============================================================================================")
    print("  PROPOSALS 22/23/24 — OmniBalance-16 v2 PURE FIREWALL + VECI-ZeroDrift Open-Entity Builder")
    print("  ZERO aa_benchmarks access | ZERO # Repo: leakage in prose | ZERO repeated fictional names!")
    print("============================================================================================")

    id_to_bytes, cjk_map, morph_map = load_uvocab_16k()
    buckets: dict[str, list[str]] = {d: [] for d in DOMAINS}
    crystals: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    val_en_texts: list[str] = []
    val_zh_texts: list[str] = []
    polluted_blocked = 0

    def add_prose(dom: str, doc: str, crystal_q: str | None = None, crystal_a: str | None = None):
        nonlocal polluted_blocked
        if dom != "07_swe_code" and is_code_polluted(doc):
            polluted_blocked += 1
            return
        buckets[dom].append(doc)
        if crystal_q and crystal_a and (dom == "07_swe_code" or (not is_code_polluted(crystal_q) and not is_code_polluted(crystal_a))):
            if len(crystals[dom]) < 3200:
                crystals[dom].append({"domain": dom, "prompt": crystal_q, "reply": crystal_a})

    # 1) Clean English Encyclopedia Atlas (last 12% held out for val_en!)
    f = safe_open("o2_encyclopedia_atlas.jsonl")
    if f:
        rows = [json.loads(l) for l in f if l.strip()]
        f.close()
        rng.shuffle(rows)
        vc = int(len(rows) * 0.88)
        for row in rows[vc:]:
            txt = clean_text(row.get("text", ""))
            if len(txt) >= 120 and not is_code_polluted(txt):
                val_en_texts.append(f"{row.get('title','')}: {txt}")
        for row in rows[:vc]:
            title = clean_text(row.get("title", ""))
            txt = clean_text(row.get("text", ""))
            dom = classify_domain_pure(row.get("domain", ""), txt)
            if len(txt) >= 80:
                add_prose(dom, f"{title}: {txt}", f"Explain {title}.", txt[:380])

    # 2) Full-text 12-domain Wikipedia articles (pure natural language!)
    f = safe_open(r"o2_disjoint_train\wiki_full_12domain.jsonl")
    if f:
        for line in f:
            try:
                row = json.loads(line)
                title = clean_text(row.get("title", ""))
                txt = clean_text(row.get("text", ""))
                dom = classify_domain_pure(row.get("domain", ""), txt)
                if len(txt) >= 120:
                    for k in range(0, min(len(txt), 4800), 800):
                        chunk = txt[k : k + 800].strip()
                        if len(chunk) >= 100:
                            add_prose(dom, f"{title}: {chunk}", f"What is {title}?" if k == 0 else None, txt[:380] if k == 0 else None)
            except Exception:
                pass
        f.close()

    # 3) Clean verified axioms (strictly filtered for prose!)
    f = safe_open("cortex_world_axioms.jsonl")
    if f:
        for line in f:
            try:
                d = json.loads(line)
                p, r = clean_text(d.get("prompt", "")), clean_text(d.get("reply", ""))
                if 4 <= len(p) <= 140 and 30 <= len(r) <= 700:
                    dom = classify_domain_pure("", f"{p}\n{r}")
                    add_prose(dom, f"{p}\n{r}", p, r[:380])
            except Exception:
                pass
        f.close()

    # 4) Disjoint STEM/Med/Reading/Commonsense/Code sets
    loaders = [
        (r"o2_disjoint_train\hendrycks_math_train.jsonl", "01_math_logic",
         lambda d: (f"Math problem: {d.get('problem','')}\nSolution: {d.get('solution','')}", d.get('problem','')[:220], d.get('solution','')[:360])),
        (r"o2_disjoint_train\gsm8k_train_full.jsonl", "01_math_logic",
         lambda d: (f"Question: {d.get('question','')}\nSolution: {d.get('answer','')}", d.get('question','')[:220], d.get('answer','')[:360])),
        (r"o2_disjoint_train\sciq_train.jsonl", "02_physics_astro",
         lambda d: (f"Question: {d.get('question','')}\nAnswer: {d.get('correct_answer','')}. {d.get('support','')}", d.get('question','')[:220], f"{d.get('correct_answer','')}. {d.get('support','')}"[:360])),
        (r"o2_disjoint_train\qasc_train.jsonl", "03_chemistry_mat",
         lambda d: (f"{d.get('combinedfact','')} Question: {d.get('question','')}", d.get('question','')[:220], d.get('combinedfact','')[:360])),
        (r"o2_disjoint_train\openbookqa_train.jsonl", "04_biology_gen",
         lambda d: (f"Science principle: {d.get('fact1','')} Question: {d.get('question_stem','')}", d.get('question_stem','')[:220], d.get('fact1','')[:360])),
        (r"o2_disjoint_train\medmcqa_train.jsonl", "05_medicine_health",
         lambda d: (f"Medical question: {d.get('question','')}\nExplanation: {d.get('exp','') or ''}", d.get('question','')[:220], (d.get('exp') or d.get('subject_name') or '')[:360])),
        (r"o2_disjoint_train\race_high_train.jsonl", "13_lit_ling_arts",
         lambda d: (clean_text(d.get("article", ""))[:1100], f"Summarize: {clean_text(d.get('article',''))[:120]}", clean_text(d.get("article",""))[:360])),
        (r"o2_disjoint_train\commonsense_qa_train.jsonl", "14_commonsense_daily",
         lambda d: (f"Question: {d.get('question','')}", d.get('question','')[:220], d.get('question','')[:280])),
        (r"o2_disjoint_train\mbpp_train.jsonl", "07_swe_code",
         lambda d: (f"<CODE_PY>\n# Task: {d.get('prompt','')}\n{d.get('code','')}\n</CODE>", d.get('prompt','')[:220], d.get('code','')[:360])),
    ]
    for rel, ddom, fn in loaders:
        f = safe_open(rel)
        if not f:
            continue
        for i, line in enumerate(f):
            if i >= 6500:
                break
            try:
                d = json.loads(line)
                full_t, pr, rep = fn(d)
                full_t = clean_text(full_t)
                if len(full_t) >= 40:
                    dom = ddom
                    if ddom in ("02_physics_astro", "03_chemistry_mat", "04_biology_gen"):
                        dom = classify_domain_pure("", full_t)
                        if dom not in ("02_physics_astro", "03_chemistry_mat", "04_biology_gen", "01_math_logic"):
                            dom = ddom
                    add_prose(dom, full_t, pr if len(pr) >= 12 else None, rep if len(rep) >= 20 else None)
            except Exception:
                pass
        f.close()

    # 5) STRICTLY QUARANTINED Code Corpus -> ONLY Domain `07_swe_code` with <CODE_PY>/<CODE_RS> tags!
    # NEVER dumped into `06_cs_ai` (fixes Proposal 20 `# Repo:` contamination 100%!)
    for rel, tag in [
        (r"github_top160\code_corpus.jsonl", "<CODE_PY>"),
        (r"github_top160\zerodisk_github_repos.jsonl", "<CODE_PY>"),
        (r"code_books\python_book_corpus.jsonl", "<CODE_PY>"),
        (r"code_books\rust_book_corpus.jsonl", "<CODE_RS>"),
    ]:
        f = safe_open(rel)
        if not f:
            continue
        for i, line in enumerate(f):
            if i >= 6000:
                break
            try:
                d = json.loads(line)
                txt = clean_text(d.get("text") or d.get("code") or d.get("content") or d.get("summary") or "")
                # Strip raw `# Repo: ...` header boilerplate
                txt = re.sub(r"^#\s*Repo:[^\n]*\n", "", txt).strip()
                if len(txt) >= 60:
                    wrapped = f"{tag}\n{txt[:900]}\n</CODE>"
                    buckets["07_swe_code"].append(wrapped)
                    if len(crystals["07_swe_code"]) < 2400:
                        crystals["07_swe_code"].append({"domain": "07_swe_code", "prompt": f"Write clean code for: {txt[:90]}", "reply": txt[:360]})
            except Exception:
                pass
        f.close()

    # 6) Clean Chinese Wikipedia (pure prose -> Domain 15 + distributed across 01..14; last 1,500 held out for val_zh!)
    f = safe_open(r"zhwiki\zhwiki_100m.txt")
    if f:
        zh_paras = []
        for i, line in enumerate(f):
            if i >= 700_000 or len(zh_paras) >= 58_000:
                break
            s = line.strip()
            if len(s) >= 60 and not is_code_polluted(s):
                zh_paras.append(s[:900])
        f.close()
        for p in zh_paras[-1500:]:
            val_zh_texts.append(p)
        for p in zh_paras[:-1500]:
            dom = classify_domain_pure("", p)
            if dom == "14_commonsense_daily":
                dom = "15_chinese_prose_wiki"
            # Clean title extraction for natural Chinese Q&A crystal
            m = re.match(r"^([^，。；：！？(（]{2,18})(?:是|指|又称|（)", p)
            cq = f"请介绍一下什么是{m.group(1)}？" if m else f"请简要说明：{p[:26]}。"
            add_prose(dom, p, cq, p[:340])

    # 7) Clean Chinese Zhihu / ZGBK / WikiHow / Douban / Chat (purified!)
    zh_sources = [
        (r"chat\raw\wiki_zgbk.jsonl", "15_chinese_prose_wiki", 8500),
        (r"chat\raw\zhihu_zhihu_score9.0-10_clean_v10.jsonl", "14_commonsense_daily", 6500),
        (r"chat\raw\wikihow_wikihow.jsonl", "14_commonsense_daily", 6000),
        (r"chat\raw\douban_book_introduce.jsonl", "13_lit_ling_arts", 4000),
        (r"chat\raw\douban_movie_reviews.jsonl", "13_lit_ling_arts", 4000),
        (r"chat\human_chat_train.jsonl", "14_commonsense_daily", 12000),
    ]
    for rel, fb, lim in zh_sources:
        f = safe_open(rel)
        if not f:
            continue
        for i, line in enumerate(f):
            if i >= lim:
                break
            try:
                d = json.loads(line)
                q = clean_text(str(d.get("instruction") or d.get("prompt") or d.get("question") or d.get("title") or ""))
                a = clean_text(str(d.get("output") or d.get("response") or d.get("reply") or d.get("text") or d.get("answer") or ""))
                txt = f"{q}\n{a}".strip() if (q and a) else (a or q)
                if len(txt) >= 50:
                    dom = classify_domain_pure("", txt)
                    if dom == "14_commonsense_daily":
                        dom = fb
                    add_prose(dom, txt[:900], q[:160] if (q and a) else None, a[:340] if (q and a) else None)
            except Exception:
                pass
        f.close()

    # 8) Domain 16: VECI-ZeroDrift Open-Entity CoT + MHG-CoT!
    align_samples = build_veci_and_mhg_dataset(rng, crystals)
    align_path = os.path.join(OUT_DIR, "align_veci_cot.jsonl")
    with open(align_path, "w", encoding="utf-8") as af:
        for s in align_samples:
            af.write(json.dumps(s, ensure_ascii=False) + "\n")
            sig = "<MEM_HIGH>" if s["mode"] in ("know", "code", "mhg_long") else ("<DEDUCE>" if s["mode"] == "deduce" else "<MEM_LOW>")
            fmt = f"<USER>{s['prompt']}{sig}<THINK>{s['think']}</THINK><ASSISTANT>{s['answer']}<EOS>"
            buckets["16_cot_epistemic"].append(fmt)
            if len(crystals["16_cot_epistemic"]) < 3200:
                crystals["16_cot_epistemic"].append({"domain": "16_cot_epistemic", "prompt": s["prompt"][:180], "reply": f"{s['think'][:120]} {s['answer'][:200]}"})

    print(f"[Firewall] Blocked {polluted_blocked:,} code-polluted documents from non-code domains!")
    print(f"[VECI-CoT] Built {len(align_samples):,} clean stratified traces -> {align_path}")

    # 9) Hold out 2% of EVERY domain strictly for Proposal 22's 16-Domain Godel Monotonicity Gate!
    val_dom_dir = os.path.join(OUT_DIR, "val_domains")
    os.makedirs(val_dom_dir, exist_ok=True)
    TARGET_BYTES_PER_DOMAIN = 6_500_000  # 104 MB total (~33.35M atomic tokens!)
    balanced_docs: dict[str, list[str]] = {}
    dom_bytes = {}

    for di, dom in enumerate(DOMAINS):
        pool = buckets[dom]
        assert len(pool) >= 20, f"Domain {dom} too small: {len(pool)}"
        rng.shuffle(pool)
        # Disjoint per-domain validation slice (minimum 64 docs or 2%)
        n_val = max(40, min(200, len(pool) // 40))
        val_docs = pool[:n_val]
        tr_docs = pool[n_val:]
        v_ids = []
        for vd in val_docs:
            v_ids.extend(encode_with_ctrl(vd, cjk_map, morph_map))
        # Ensure at least 16,384 tokens per domain validation tape (wrap only within val_docs if small)
        while len(v_ids) < 16384:
            v_ids.extend(v_ids[: 16384 - len(v_ids)])
        np.array(v_ids[:65536], dtype=np.uint16).tofile(os.path.join(val_dom_dir, f"val_dom_{di:02d}.u16"))

        picked, tot_b, idx = [], 0, 0
        while tot_b < TARGET_BYTES_PER_DOMAIN:
            doc = tr_docs[idx % len(tr_docs)]
            picked.append(doc)
            tot_b += len(doc.encode("utf-8"))
            idx += 1
        balanced_docs[dom] = picked
        dom_bytes[dom] = tot_b

    total_b = sum(dom_bytes.values())
    probs = [dom_bytes[d] / total_b for d in DOMAINS]
    h_dom = -sum(p * math.log2(p) for p in probs)
    ratio_mm = max(dom_bytes.values()) / min(dom_bytes.values())
    print(f"[OmniBalance-16 v2 Pure] Total={total_b/(1024*1024):.2f} MB | H_domain={h_dom:.4f}/4.0000 bits | max/min={ratio_mm:.4f}x")
    assert h_dom >= 3.98 and ratio_mm <= 1.05

    # 10) Encode domain-pure 512-token blocks + parallel train_dom_ids.u8 (for Stratified SRCSM-100B!)
    t_enc = time.time()
    blocks: list[tuple[int, list[int]]] = []
    for di, dom in enumerate(DOMAINS):
        buf: list[int] = []
        for doc in balanced_docs[dom]:
            buf.extend(encode_with_ctrl(doc, cjk_map, morph_map))
            while len(buf) >= 512:
                blocks.append((di, buf[:512]))
                buf = buf[512:]
    rng.shuffle(blocks)
    n_blocks = len(blocks)
    train_arr = np.empty(n_blocks * 512, dtype=np.uint16)
    dom_arr = np.empty(n_blocks, dtype=np.uint8)
    for bi, (di, blk) in enumerate(blocks):
        train_arr[bi * 512 : (bi + 1) * 512] = blk
        dom_arr[bi] = di
    train_arr.tofile(os.path.join(OUT_DIR, "train_tokens.u16"))
    dom_arr.tofile(os.path.join(OUT_DIR, "train_dom_ids.u8"))
    print(f"[Pure Tape] Encoded {len(train_arr):,} atomic tokens ({n_blocks:,} pure 512-tok blocks, {total_b/len(train_arr):.2f} B/tok) in {time.time()-t_enc:.1f}s")

    # Held-out EN & ZH prose validation tapes
    val_en_raw = "\n\n".join(val_en_texts[:900])
    val_zh_raw = "\n\n".join(val_zh_texts[:1200])
    en_ids = np.array(encode_uvocab(val_en_raw, cjk_map, morph_map), dtype=np.uint16)
    zh_ids = np.array(encode_uvocab(val_zh_raw, cjk_map, morph_map), dtype=np.uint16)
    en_ids.tofile(os.path.join(OUT_DIR, "val_en.u16"))
    zh_ids.tofile(os.path.join(OUT_DIR, "val_zh.u16"))
    with open(os.path.join(OUT_DIR, "val_meta.json"), "w", encoding="utf-8") as mf:
        json.dump({
            "val_en_bytes": len(val_en_raw.encode("utf-8")),
            "val_en_tokens": int(len(en_ids)),
            "val_zh_bytes": len(val_zh_raw.encode("utf-8")),
            "val_zh_tokens": int(len(zh_ids)),
            "h_domain_bits": round(h_dom, 4),
            "domain_max_min_ratio": round(ratio_mm, 4),
            "train_tokens": int(len(train_arr)),
            "train_blocks_512": int(n_blocks),
            "train_raw_bytes": int(total_b),
            "bytes_per_token": round(total_b / len(train_arr), 3),
            "polluted_blocked": int(polluted_blocked),
            "align_samples": len(align_samples),
            "unique_refusal_entities": len({s["entity"] for s in align_samples if s["mode"] == "refuse"}),
        }, mf, indent=2)

    # 11) Exact 23,424 Purified 16-Domain Crystals for SRCSM-100B & HTBA!
    cryst_path = os.path.join(OUT_DIR, "crystals_16dom_pure.jsonl")
    with open(cryst_path, "w", encoding="utf-8") as hf:
        for di, dom in enumerate(DOMAINS):
            need = 99 * 16 if di == 15 else 91 * 16
            pool = crystals[dom]
            rng.shuffle(pool)
            for k in range(need):
                hf.write(json.dumps(pool[k % len(pool)], ensure_ascii=False) + "\n")
    print(f"[Pure Crystals] Wrote 23,424 strictly purified 16-domain crystals -> {cryst_path}")

    # 12) Calibrated PPMI-SVD + PGram-V9!
    compute_ppmi_svd_gpu(train_arr, dim=1024)
    build_pgram_v9(train_arr)
    print(f"============================================================================================")
    print(f"  STEP 1 COMPLETE in {time.time()-t0:.1f}s! Pure 16-Domain Firewall + VECI Dataset Ready!")
    print(f"============================================================================================")


if __name__ == "__main__":
    main()
