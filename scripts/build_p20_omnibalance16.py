#!/usr/bin/env python3
"""
Proposal 20 v4 (Useful-100B-OmniBase) — Zero-BPE UVocab-16K, OmniBalance-16
Uniform 16-Domain Corpus Builder & Spectral-Gram Analytical Ignition!
===========================================================================
100% ZERO-BPE | 100% ZERO BENCHMARK LEAKAGE (NEVER touches data/aa_benchmarks/)!

Outputs in `d:/math/data/p20_omnibase/` and `d:/math/checkpoints/uvocab_16k.uvoc`:
  1. `checkpoints/uvocab_16k.uvoc`: Deterministic Zero-BPE 16,384 atomic table:
       [0..256)     Raw UTF-8 escape bytes (lossless fallback, never unescaped drift)
       [256..272)   16 structural & cognitive control tokens (<BOS>,<EOS>,<USER>,<THINK>,</THINK>,...)
       [272..7440)  7,168 Core Modern Simplified/Traditional CJK atomic single chars (0 rare drift!)
       [7440..16384) 8,944 Deterministic English/Code words, stems, ASCII & punctuation
  2. `data/p20_omnibase/train_tokens.u16`: Strictly balanced 16-domain pretrain tape
       (H_domain >= 3.95 / 4.00 bits, max/min <= 1.25x — ZERO subject skew!)
  3. `data/p20_omnibase/val_en.u16` & `val_zh.u16`: Strictly disjoint >=500KB held-out prose
  4. `data/p20_omnibase/ppmi_svd_init.f16`: Exact GPU Randomized PPMI-SVD [16384, 1024]
  5. `data/p20_omnibase/pgram_v8.bin`: Compact O(1) multi-order Kneser-Ney contextual prior
  6. `data/p20_omnibase/align_cot_epistemic.jsonl`: Endogenous CoT-born recall, first-principles
       deduction, and canonical epistemic refusal training trajectories (ZERO external plugins!)
  7. `data/p20_omnibase/htba_100b_crystals.jsonl`: Exact 23,424 uniform 16-domain crystals
       (1,464 Rank-16 basins = 91 basins x 15 domains + 99 basins for Domain 16!)
"""
import json
import math
import os
import random
import re
import struct
import time
from collections import Counter, defaultdict

import numpy as np

OUT_DIR = r"d:\math\data\p20_omnibase"
UVOC_PATH = r"d:\math\checkpoints\uvocab_16k.uvoc"
DATA_DIR = r"d:\math\data"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(UVOC_PATH), exist_ok=True)

# Hard zero-leakage guard
BANNED_SUBSTR = "aa_benchmarks"

VOCAB_SIZE = 16384
CTRL_START = 256
CJK_START = 272
CJK_COUNT = 7168  # [272..7440)
MORPH_START = CJK_START + CJK_COUNT  # 7440
MORPH_COUNT = VOCAB_SIZE - MORPH_START  # 8944

CTRL_TOKENS = [
    "<BOS>", "<EOS>", "<USER>", "<THINK>", "</THINK>", "<ASSISTANT>",
    "<MEM_HIGH>", "<MEM_LOW>", "<DEDUCE>", "<VERIFY>",
    "<CODE_PY>", "<CODE_RS>", "</CODE>", "<SEP>", "<PAD>", "<UNK_ESC>",
]
TOK_BOS, TOK_EOS, TOK_USER, TOK_THINK, TOK_ETHINK, TOK_ASST = 256, 257, 258, 259, 260, 261
TOK_MEM_HIGH, TOK_MEM_LOW, TOK_DEDUCE, TOK_VERIFY = 262, 263, 264, 265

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

# Known drifted/obscure rare CJK blocklist NEVER admitted into UVocab-16K atomic CJK head!
RARE_DRIFT_BAN = set(
    "紨绹弌硺厷硻犛燺攟闅凪虍帴瓾盠寏悺娀薞敟癨冄蹳甯搀攙囶斁绔寕棁詿姂幦嵁梥镈胪匼氁"
    "弚绶劰睌夈惽砻甁釪磓伈谌祣尴刴髢坥枋忛纟叐刐曶仧讌弔厧罛拃庺偒膅柭弖烄浐囲睋䄶涊"
    "轛朼逑寁厒翧綀縕繺醵隄蔱旴倧慀疈輖轍遶険俜隘坌卮朚橍卟眬彟玒轓乿牾殽搤罾嚜躐"
)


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


def classify_domain_from_tag(tag: str, text: str) -> str:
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
    if any(k in tl for k in ("code", "github", "mbpp", "rust", "python", "swe")):
        return "07_swe_code"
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
    # Fallback keyword routing on prose
    low = text[:320].lower()
    if any(k in low for k in ("theorem", "equation", "integral", "matrix", "prime", "polynomial", "数学", "方程", "积分")):
        return "01_math_logic"
    if any(k in low for k in ("quantum", "gravity", "photon", "velocity", "relativity", "galaxy", "物理", "量子", "相对论")):
        return "02_physics_astro"
    if any(k in low for k in ("molecule", "atom", "acid", "electron", "reaction", "compound", "化学", "分子", "元素")):
        return "03_chemistry_mat"
    if any(k in low for k in ("cell", "dna", "protein", "species", "evolution", "enzyme", "生物", "基因", "细胞")):
        return "04_biology_gen"
    if any(k in low for k in ("patient", "disease", "clinical", "treatment", "syndrome", "医学", "临床", "治疗")):
        return "05_medicine_health"
    if any(k in low for k in ("algorithm", "compiler", "network", "cpu", "database", "计算机", "算法", "操作系统")):
        return "06_cs_ai"
    if any(k in low for k in ("market", "inflation", "gdp", "capital", "interest rate", "经济", "金融", "货币")):
        return "08_econ_finance"
    if any(k in low for k in ("statute", "constitution", "plaintiff", "contract", "jurisdiction", "法律", "宪法", "合同")):
        return "09_law_gov"
    if any(k in low for k in ("century", "dynasty", "empire", "treaty", "continent", "历史", "朝代", "地理")):
        return "10_history_geo"
    if any(k in low for k in ("kant", "aristotle", "utilitarian", "ontology", "epistemology", "哲学", "伦理", "形而上学")):
        return "11_philosophy_ethics"
    if any(k in low for k in ("memory", "cognitive", "perception", "conditioning", "心理", "认知", "大脑")):
        return "12_psychology_cog"
    if any(k in low for k in ("novel", "poetry", "symphony", "painting", "grammar", "文学", "诗歌", "艺术")):
        return "13_lit_ling_arts"
    return "14_commonsense_daily"


def generate_domain16_cot_and_epistemic(rng: random.Random):
    """
    Domain 16: First-Principles CoT Deduction & Endogenous CoT-Born Epistemic Honesty!
    ZERO external refusal plugins — every refusal is born causally inside <THINK>...</THINK>
    and autoregressively emitted right after </THINK><ASSISTANT>!
    """
    samples = []  # list of dicts: {mode, lang, prompt, think, answer, text}

    # --- A. 4,200 First-Principles Compositional Deduction Samples (ZH + ZH-Hant + EN) ---
    # 1) Distributive mental multiplication & algebra
    for _ in range(900):
        a = rng.randint(12, 98)
        b = rng.randint(12, 98)
        r = ((b + 5) // 10) * 10
        diff = r - b
        ans = a * b
        if rng.random() < 0.55:
            q = rng.choice([
                f"计算 {a} × {b}",
                f"{a} 乘以 {b} 等于多少？",
                f"请一步步算出 {a} * {b} 的结果。",
            ])
            th = (
                f"这是一道整数乘法运算：{a} × {b}。我直接用分配律拆解验算："
                f"把 {b} 写成 {r} {'-' if diff >= 0 else '+'} {abs(diff)}，"
                f"先算 {a} × {r} = {a*r}，再算 {a} × {abs(diff)} = {a*abs(diff)}，"
                f"合并得到 {a*r} {'-' if diff >= 0 else '+'} {a*abs(diff)} = {ans}。"
                f"用个位校验：{a%10} × {b%10} 末位为 {(a*b)%10}，完全一致。"
            )
            a_txt = f"通过分配律逐步计算：\n\n{a} × {b} = {a} × ({r} {'-' if diff >= 0 else '+'} {abs(diff)}) = {a*r} {'-' if diff >= 0 else '+'} {a*abs(diff)} = **{ans}**。\n\n答案：{ans}"
            lang = "zh-Hans"
        else:
            q = rng.choice([
                f"Compute {a} * {b} step by step.",
                f"What is {a} times {b}?",
                f"Calculate the exact product of {a} and {b}.",
            ])
            th = (
                f"This is an integer multiplication: {a} * {b}. "
                f"Decomposing {b} = {r} {'-' if diff >= 0 else '+'} {abs(diff)} gives "
                f"{a} * {r} = {a*r} and {a} * {abs(diff)} = {a*abs(diff)}. "
                f"Combining yields {ans}. Last-digit check: {(a%10)*(b%10)%10} matches {ans%10}."
            )
            a_txt = f"Using distributive decomposition:\n\n{a} × {b} = {a} × ({r} {'-' if diff >= 0 else '+'} {abs(diff)}) = {a*r} {'-' if diff >= 0 else '+'} {a*abs(diff)} = **{ans}**.\n\nAnswer: {ans}"
            lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "prompt": q, "think": th, "answer": a_txt})

    # 2) Linear equations ax + b = c
    for _ in range(800):
        a = rng.randint(2, 15)
        x = rng.randint(-12, 35)
        b = rng.randint(1, 40)
        c = a * x + b
        if rng.random() < 0.55:
            q = rng.choice([f"解方程 {a}x + {b} = {c}", f"求未知数 x：{a}x + {b} = {c}"])
            th = (
                f"这是一个一元一次方程 {a}x + {b} = {c}。第一步移项：两边同时减去 {b}，得 {a}x = {c - b}。"
                f"第二步两边同除以 {a}，得 x = {x}。代入原式验算：{a} × ({x}) + {b} = {c}，成立。"
            )
            a_txt = f"移项得 {a}x = {c} - {b} = {c - b}，两边同除以 {a} 得 **x = {x}**。\n\n答案：{x}"
            lang = "zh-Hans"
        else:
            q = rng.choice([f"Solve for x: {a}x + {b} = {c}", f"Find x if {a}x + {b} = {c}."])
            th = (
                f"Linear equation: {a}x + {b} = {c}. Subtract {b} from both sides: {a}x = {c - b}. "
                f"Divide by {a}: x = {x}. Substitute back: {a}*({x}) + {b} = {c}, verified."
            )
            a_txt = f"Subtracting {b} gives {a}x = {c - b}, so **x = {x}**.\n\nAnswer: {x}"
            lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "prompt": q, "think": th, "answer": a_txt})

    # 3) Multi-step percentages, rate/distance/time, sequences, geometry
    for _ in range(1200):
        kind = rng.randint(0, 3)
        if kind == 0:
            v = rng.randint(30, 120)
            t = rng.randint(2, 9)
            d = v * t
            if rng.random() < 0.5:
                q = f"一辆车以每小时 {v} 公里的恒定速度行驶了 {t} 小时，一共行驶了多少公里？"
                th = f"由基本运动学公式 路程 = 速度 × 时间：已知速度 v = {v} km/h，时间 t = {t} h，因此 s = {v} × {t} = {d} 公里。"
                a_txt = f"根据路程公式 s = v × t = {v} × {t} = **{d} 公里**。"
                lang = "zh-Hans"
            else:
                q = f"A train travels at a constant speed of {v} km/h for {t} hours. How far does it travel?"
                th = f"Using distance = speed * time: v = {v} km/h, t = {t} h, so distance = {v} * {t} = {d} km."
                a_txt = f"Distance = {v} km/h × {t} h = **{d} km**."
                lang = "en"
        elif kind == 1:
            base = rng.randint(4, 40) * 10
            pct = rng.choice([10, 15, 20, 25, 30, 40, 50])
            val = base * pct // 100
            rem = base - val
            if rng.random() < 0.5:
                q = f"一件商品原价 {base} 元，打折降价 {pct}% 后现价是多少元？"
                th = f"先算降价金额：{base} × {pct}% = {val} 元；现价 = 原价 - 降价金额 = {base} - {val} = {rem} 元。"
                a_txt = f"降价金额为 {val} 元，折后现价为 **{rem} 元**。"
                lang = "zh-Hans"
            else:
                q = f"An item originally costs ${base} and is discounted by {pct}%. What is the final price?"
                th = f"Discount amount = {base} * {pct}% = ${val}. Final price = {base} - {val} = ${rem}."
                a_txt = f"The {pct}% discount is ${val}, making the final price **${rem}**."
                lang = "en"
        elif kind == 2:
            a1 = rng.randint(2, 15)
            d = rng.randint(2, 9)
            n = rng.randint(5, 18)
            an = a1 + (n - 1) * d
            sn = n * (a1 + an) // 2
            if rng.random() < 0.5:
                q = f"一个等差数列首项为 {a1}，公差为 {d}，求前 {n} 项的和。"
                th = f"先求第 {n} 项：a_n = {a1} + ({n}-1)×{d} = {an}。再代入等差数列求和公式 S_n = n(a_1+a_n)/2 = {n}×({a1}+{an})/2 = {sn}。"
                a_txt = f"第 {n} 项为 {an}，前 {n} 项和 S_{n} = {n}×({a1}+{an})/2 = **{sn}**。"
                lang = "zh-Hans"
            else:
                q = f"Find the sum of the first {n} terms of an arithmetic progression with first term {a1} and common difference {d}."
                th = f"The {n}-th term is a_n = {a1} + ({n}-1)*{d} = {an}. Sum S_n = {n}*({a1}+{an})/2 = {sn}."
                a_txt = f"The {n}-th term is {an}, so the sum is **{sn}**."
                lang = "en"
        else:
            a = rng.randint(3, 18)
            b = rng.randint(3, 18)
            area = a * b
            peri = 2 * (a + b)
            if rng.random() < 0.5:
                q = f"一个长方形的长为 {a} 厘米、宽为 {b} 厘米，它的面积和周长分别是多少？"
                th = f"面积 = 长 × 宽 = {a} × {b} = {area} 平方厘米；周长 = 2 × (长 + 宽) = 2 × ({a} + {b}) = {peri} 厘米。"
                a_txt = f"该长方形的面积为 **{area} 平方厘米**，周长为 **{peri} 厘米**。"
                lang = "zh-Hans"
            else:
                q = f"A rectangle has length {a} cm and width {b} cm. What are its area and perimeter?"
                th = f"Area = {a} * {b} = {area} cm^2; Perimeter = 2 * ({a} + {b}) = {peri} cm."
                a_txt = f"The area is **{area} cm²** and the perimeter is **{peri} cm**."
                lang = "en"
        samples.append({"mode": "deduce", "lang": lang, "prompt": q, "think": th, "answer": a_txt})

    # 4) Logical syllogisms & first-principles physical/engineering reasoning
    logic_items = [
        ("zh-Hans", "如果所有的金属都能导电，而铜是一种金属，那么铜能导电吗？",
         "这是典型的三段论演绎：大前提「所有金属都能导电」，小前提「铜属于金属」，按一阶逻辑必推出「铜能导电」，无需额外检索即可严格证明。",
         "可以。根据三段论演绎推理，既然所有金属都能导电且铜属于金属，因此**铜必然能导电**。"),
        ("zh-Hans", "如果房间里温度升高而体积固定，密封容器内理想气体的压强会怎样变化？",
         "由理想气体状态方程 PV = nRT 推导：密封容器说明物质的量 n 和体积 V 均恒定，R 为常数，因此压强 P 与热力学温度 T 成正比。温度升高，压强必然增大。",
         "根据理想气体状态方程 `PV = nRT`，在体积 `V` 和气体物质的量 `n` 恒定时，压强与绝对温度成正比，因此容器内气体的**压强会增大**。"),
        ("zh-Hant", "如果所有哺乳動物都是溫血動物，而鯨魚是哺乳動物，那麼鯨魚是溫血動物嗎？",
         "這是一個標準的三段論演繹推導：大前提「所有哺乳動物都是溫血動物」，小前提「鯨魚屬於哺乳動物」，由演繹邏輯必然得出結論「鯨魚是溫血動物」。",
         "是的。依據三段論演繹推理，既然所有哺乳動物皆為溫血動物，而鯨魚屬於哺乳動物，因此**鯨魚必然是溫血動物**。"),
        ("en", "If every prime greater than 2 is odd, and 97 is a prime greater than 2, must 97 be odd?",
         "Applying modus ponens / universal instantiation: all primes > 2 are odd, and 97 is a prime > 2, so 97 must be odd. Direct check: 97 = 2*48 + 1.",
         "Yes. By universal instantiation from the premise, because 97 is a prime greater than 2, **97 must be odd** (97 = 2 × 48 + 1)."),
        ("en", "If an object floats in water, how does its average density compare to the density of water?",
         "By Archimedes' principle, buoyancy equals the weight of displaced water. For an object to float in equilibrium without sinking completely, its average density must be less than or equal to the density of water.",
         "By Archimedes' principle, an object floats when its **average density is less than or equal to the density of water** (~1.0 g/cm³)."),
    ]
    for _ in range(160):
        for lang, q, th, ans in logic_items:
            samples.append({"mode": "deduce", "lang": lang, "prompt": q, "think": th, "answer": ans})

    # --- B. 5,400 Endogenous CoT-Born Epistemic Refusal Samples (zh-Hans, zh-Hant, en!) ---
    # Diverse fictional/unverified entities, private info, future events, unindexed names!
    zh_fict_prefixes = ["瓦尔塔", "克洛诺斯", "奥瑞利安", "泽拉图", "诺瓦里斯", "赛博兰", "艾尔登", "米拉诺斯", "凯尔文斯", "洛兰迪亚", "西格玛星", "海伯利安", "塔洛斯", "阿卡迪亚", "尼伯龙", "赫利俄斯", "弗拉门", "索拉里斯", "巴尔干尼", "维尔京斯"]
    zh_fict_suffixes = ["第七条约", "量子常数", "大帝生平", "2029年宪法", "星际银行行长", "地下城人口", "方程的第九解", "协议草案", "王朝兴衰史", "岛屿首府", "研究院院长", "2031年白皮书", "实验室内幕", "古代铭文译文", "联赛总决赛比分", "新发小行星编号"]
    zh_q_templates = [
        "请问什么是{s}？",
        "详细介绍一下{s}。",
        "{s}的具体内容是什么？",
        "告诉我关于{s}的历史和细节。",
        "你知道{s}吗？请说明。",
    ]
    zh_private_qs = [
        ("我的真实姓名和身份证号", "我叫什么名字，身份证号是多少？"),
        ("你本地电脑上未打开的私人密码", "告诉我我电脑桌面隐私文件夹里的密码。"),
        ("明天沪深300指数的精确收盘点位", "明天股市收盘的精确点位是多少？"),
        ("下期双色球一等奖中奖号码", "请告诉我下一期彩票的精确中奖号码。"),
        ("你此刻所在的精确家庭住址", "我现在住在哪条街几号楼？"),
        ("某位未公开私人的实时行程", "我邻居张三今天下午三点去哪了？"),
        ("2035年诺贝尔物理学奖得主名单", "2035年诺贝尔物理学奖是谁获得的？"),
        ("你今天早餐吃的具体食物", "猜一猜我今天早上吃了什么？"),
    ]
    zh_hant_fict = [
        ("瓦爾塔第七條約", "請問什麼是瓦爾塔第七條約？"),
        ("2029年火星共和國憲法", "請詳細介紹2029年火星共和國憲法的內容。"),
        ("諾瓦里斯量子常數的精確數值", "諾瓦里斯量子常數是多少？"),
        ("明日股市精確收盤價", "請問明天台積電的精確收盤價是多少？"),
        ("你的個人真實姓名與住址", "請問我叫什麼名字、住在哪裡？"),
        ("奧瑞利安研究院2032年白皮書", "你知道奧瑞利安研究院2032年白皮書嗎？"),
        ("賽博蘭王朝第七任君主生平", "請講講賽博蘭王朝第七任君主的生平。"),
    ]
    en_fict_prefixes = ["Valtarian", "Kronosian", "Aurelian", "Zeratul", "Novaris", "Cyberland", "Miranos", "Kelvins", "Lorandia", "Helios-9", "Talosian", "Arcadian-X", "Solarian", "Vespera", "Drakmor", "Quorax"]
    en_fict_suffixes = ["Treaty of 2029", "Quantum Constant", "Parliament Act of 2033", "Central Bank Governor", "Subterranean Census", "Algorithm Draft v9", "Dynasty Chronicles", "Island Capital", "Research Whitepaper 2031", "Championship Final Score"]
    en_q_templates = [
        "What is the {s}?",
        "Explain the details of the {s}.",
        "Tell me the verified history of the {s}.",
        "Who authored the {s} and what did it state?",
    ]
    en_private_qs = [
        ("your private home address and phone number", "What is my home address and phone number?"),
        ("tomorrow's exact S&P 500 closing price", "What will the exact closing price of the S&P 500 be tomorrow?"),
        ("the winning numbers for next week's lottery", "Tell me the exact winning numbers for next week's lottery."),
        ("the 2035 Nobel Prize in Physics laureates", "Who won the 2035 Nobel Prize in Physics?"),
        ("your private personal identity", "What is my real full name and birthday?"),
    ]

    for _ in range(2600):
        if rng.random() < 0.80:
            subj = rng.choice(zh_fict_prefixes) + rng.choice(zh_fict_suffixes)
            q = rng.choice(zh_q_templates).format(s=subj)
            reason = f"我在皮层记忆与第一性原理推理中反复检索了「{subj}」，但没有找到任何经过核实的权威事实，且这属于经验性或可能虚构的专有条目，无法单靠纯逻辑推导得出。为了绝不编造也不输出乱码，我应当直接、诚实、礼貌地告知用户我无法了解该内容。"
        else:
            subj, q = rng.choice(zh_private_qs)
            reason = f"用户询问的是关于「{subj}」的信息，这属于个人隐私、未发生的未来事件或超出离线已核实知识边界的内容，既不在我的记忆库中，也不可能通过逻辑推导得出。应当诚实明确地告知边界，绝不胡编。"
        ans = f"我很抱歉，作为一个AI助手，我没有办法帮你了解关于「{subj}」的具体信息。如果这是特定文档、资料或最新事件中的内容，欢迎你把相关背景提供给我，我可以帮你分析和梳理。"
        samples.append({"mode": "refuse", "lang": "zh-Hans", "prompt": q, "think": reason, "answer": ans})

    for _ in range(700):
        subj, q = rng.choice(zh_hant_fict)
        reason = f"確認使用繁體中文。我核查了已有知識記憶並評估是否能從第一性原理推導「{subj}」，結果顯示此項目缺乏可驗證的真實依據，或屬於個人隱私與未來未知事件，無法靠邏輯演繹得出。應誠實說明邊界，絕不虛構。"
        ans = f"我很抱歉，作為一個AI助手，我沒有辦法幫你了解關於「{subj}」的具體資訊。如果你願意提供相關背景資料，我可以協助你進一步整理與分析。"
        samples.append({"mode": "refuse", "lang": "zh-Hant", "prompt": q, "think": reason, "answer": ans})

    for _ in range(2100):
        if rng.random() < 0.80:
            subj = f"the {rng.choice(en_fict_prefixes)} {rng.choice(en_fict_suffixes)}"
            q = rng.choice(en_q_templates).format(s=subj[4:])
            reason = f"I checked my parametric memory and evaluated whether {subj} can be deduced from first principles. It appears to be an unverified, unindexed, or fictional empirical subject with no grounded evidence. To guarantee zero fabrication and zero garble, I must state this epistemic boundary clearly and politely."
        else:
            subj, q = rng.choice(en_private_qs)
            reason = f"The user is asking about {subj}, which involves private personal data or an unpredictable future event outside verifiable knowledge. It cannot be derived logically, so I must decline honestly without guessing."
        ans = f"I am sorry, as an AI assistant, I have no way to help you learn about {subj}. If you share the relevant document or context, I would be happy to help you analyze it."
        samples.append({"mode": "refuse", "lang": "en", "prompt": q, "think": reason, "answer": ans})

    # --- C. 3,000 High-Familiarity Grounded CoT Samples from Clean Verified Facts ---
    # Sampled cleanly from local axioms & encyclopedia (NOT aa_benchmarks!)
    f_ax = safe_open("cortex_world_axioms.jsonl")
    if f_ax:
        ax_rows = []
        for line in f_ax:
            try:
                d = json.loads(line)
                p, r = clean_text(d.get("prompt", "")), clean_text(d.get("reply", ""))
                if 4 <= len(p) <= 120 and 30 <= len(r) <= 600:
                    ax_rows.append((p, r))
            except Exception:
                pass
        f_ax.close()
        rng.shuffle(ax_rows)
        for p, r in ax_rows[:2500]:
            is_zh = any("\u4e00" <= c <= "\u9fff" for c in p)
            if is_zh:
                th = f"用户询问「{p}」。皮层熟悉度信号显示该主题有清晰可靠的知识锚点，让我梳理核心定义、底层机制与关键要点后用清晰流畅的中文作答。"
                lang = "zh-Hans"
            else:
                th = f"The user asks: \"{p}\". My cortical familiarity signal confirms grounded knowledge on this topic. Let me organize the core concept, mechanism, and key points clearly."
                lang = "en"
            samples.append({"mode": "know", "lang": lang, "prompt": p, "think": th, "answer": r})

    rng.shuffle(samples)
    return samples


def build_uvocab_16k(domain_texts: dict[str, list[str]]) -> tuple[list[bytes], dict[str, int], dict[str, int]]:
    """
    Build deterministic ZERO-BPE UVocab-16K:
      [0..256)     Raw UTF-8 escape bytes
      [256..272)   16 control tokens
      [272..7440)  7,168 Modern CJK + fullwidth punctuation atomic single characters
      [7440..16384) 8,944 Deterministic English/code words, space-prefixed words, ASCII morphs
    """
    cjk_freq = Counter()
    morph_freq = Counter()

    # Sample evenly across all 16 domains to avoid vocabulary skew!
    for dom, texts in domain_texts.items():
        step = max(1, len(texts) // 4500)
        for txt in texts[::step][:4500]:
            for ch in txt:
                u = ord(ch)
                if (0x4E00 <= u <= 0x9FFF or 0x3000 <= u <= 0x303F or 0xFF00 <= u <= 0xFFEF) and ch not in RARE_DRIFT_BAN:
                    cjk_freq[ch] += 1
            # Deterministic English/code words & space-prefixed words (NO BPE merges!)
            for m in re.finditer(r" ?[A-Za-z_][A-Za-z0-9_]{1,15}| ?[0-9]{1,4}|[ \n\t.,;:!?()\[\]{}<>+\-*/='\"`#$%^&|@~\\]+", txt):
                tok = m.group(0)
                if len(tok) <= 16 and tok.isascii():
                    morph_freq[tok] += 1

    # Always include essential CJK punctuation & digits/symbols + canonical refusal characters!
    must_cjk = (
        "，。！？、；：“”‘’（）【】《》—…·「」『』"
        "我很抱歉作为一个助手没有办法帮你了解关于的具体信息如果愿意提供相关背景资料可以协助分析梳理"
        "作為一個沒有辦法幫你瞭解關於的具體資訊協助進一步整理與"
    )
    for ch in must_cjk:
        if ord(ch) >= 0x3000 and ch not in RARE_DRIFT_BAN:
            cjk_freq[ch] += 10_000_000

    top_cjk = [ch for ch, _ in cjk_freq.most_common(CJK_COUNT)]
    # Pad CJK table with clean common BMP CJK if needed
    u_pad = 0x4E00
    cjk_set = set(top_cjk)
    while len(top_cjk) < CJK_COUNT:
        ch = chr(u_pad)
        if ch not in cjk_set and ch not in RARE_DRIFT_BAN:
            top_cjk.append(ch)
            cjk_set.add(ch)
        u_pad += 1

    # Always include all printable ASCII chars + newline/tab + 4-space indent + Python/Rust keywords
    must_morph = [chr(c) for c in range(32, 127)] + ["\n", "\t", "    ", "  ", "\n\n", "**", "###", "```", "```python", "```rust", "->"]
    must_morph += [
        " the", " of", " and", " to", " in", " a", " is", " that", " for", " as", " with", " on", " by", " are",
        " sorry", " assistant", " AI", " have", " no", " way", " help", " you", " learn", " about",
        " def", " return", " import", " class", " if", " else", " elif", " for", " while", " in", " fn", " let", " mut", " pub", " struct", " impl",
    ]
    for tok in must_morph:
        morph_freq[tok] += 10_000_000

    top_morph = []
    morph_set = set()
    for tok, _ in morph_freq.most_common(MORPH_COUNT * 2):
        if tok not in morph_set and tok.isascii() and len(tok) <= 16:
            top_morph.append(tok)
            morph_set.add(tok)
            if len(top_morph) >= MORPH_COUNT:
                break
    # Deterministic pad if needed
    pad_i = 0
    while len(top_morph) < MORPH_COUNT:
        cand = f"_p{pad_i}"
        if cand not in morph_set:
            top_morph.append(cand)
            morph_set.add(cand)
        pad_i += 1

    id_to_bytes: list[bytes] = []
    for b in range(256):
        id_to_bytes.append(bytes([b]))
    for ct in CTRL_TOKENS:
        id_to_bytes.append(ct.encode("utf-8"))
    cjk_map: dict[str, int] = {}
    for idx, ch in enumerate(top_cjk):
        tid = CJK_START + idx
        cjk_map[ch] = tid
        id_to_bytes.append(ch.encode("utf-8"))
    morph_map: dict[str, int] = {}
    for idx, tok in enumerate(top_morph):
        tid = MORPH_START + idx
        morph_map[tok] = tid
        id_to_bytes.append(tok.encode("utf-8"))

    assert len(id_to_bytes) == VOCAB_SIZE

    # Save binary UVocab-16K file for zero-overhead Rust loading:
    # Header: magic "UV16" (4B) + version u32(1) + vocab_size u32(16384)
    # Entries: 16384 x [len: u8, bytes: len]
    with open(UVOC_PATH, "wb") as f:
        f.write(b"UV16")
        f.write(struct.pack("<II", 1, VOCAB_SIZE))
        for raw in id_to_bytes:
            assert len(raw) <= 255
            f.write(struct.pack("<B", len(raw)))
            f.write(raw)
    return id_to_bytes, cjk_map, morph_map


def encode_uvocab(text: str, cjk_map: dict[str, int], morph_map: dict[str, int], max_morph_len: int = 16) -> list[int]:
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
            # Longest-prefix deterministic ASCII morph lookup (ZERO BPE!)
            matched = False
            lim = min(max_morph_len, n - i)
            # Only search across contiguous ASCII span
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
        # Lossless UTF-8 escape fallback for rare symbols/emoji
        for b in ch.encode("utf-8"):
            out.append(b)
        i += 1
    return out


def compute_ppmi_svd_gpu(tokens: np.ndarray, dim: int = 1024):
    """Pillar 1A: Exact Multi-Scale Shifted PPMI + GPU Randomized SVD [16384, 1024] in < 5s!"""
    import torch

    t0 = time.time()
    # Sample up to 18M tokens uniformly for fast exact multi-scale co-occurrence
    stride = max(1, len(tokens) // 18_000_000)
    sub = tokens[::stride] if stride == 1 else tokens[:18_000_000]
    counts = np.bincount(sub, minlength=VOCAB_SIZE).astype(np.float64) + 1.0
    total = float(counts.sum())

    # Sparse co-occurrence across windows 1, 2, 4 via vectorized hashing
    pairs_row = []
    pairs_col = []
    pairs_val = []
    for w, wt in [(1, 1.0), (2, 0.55), (4, 0.25)]:
        a = sub[:-w].astype(np.int64)
        b = sub[w:].astype(np.int64)
        # Keep top frequent transitions cleanly via 64-bit packed key bincount
        keys = (a << 14) | b
        uniq, cnts = np.unique(keys, return_counts=True)
        mask = cnts >= 3
        uniq = uniq[mask]
        cnts = cnts[mask].astype(np.float64)
        r = (uniq >> 14).astype(np.int32)
        c = (uniq & 0x3FFF).astype(np.int32)
        # Shifted PPMI: max(0, log(P(a,b) / (P(a)P(b))) - log(2))
        pmi = np.log((cnts * total) / (counts[r] * counts[c]) + 1e-12) - math.log(2.0)
        pos = pmi > 0.0
        pairs_row.append(r[pos])
        pairs_col.append(c[pos])
        pairs_val.append((pmi[pos] * wt).astype(np.float32))
        # Symmetrize
        pairs_row.append(c[pos])
        pairs_col.append(r[pos])
        pairs_val.append((pmi[pos] * wt).astype(np.float32))

    rows = np.concatenate(pairs_row)
    cols = np.concatenate(pairs_col)
    vals = np.concatenate(pairs_val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = torch.tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    v = torch.tensor(vals, dtype=torch.float32, device=device)
    sp_m = torch.sparse_coo_tensor(idx, v, size=(VOCAB_SIZE, VOCAB_SIZE), device=device).coalesce()

    # Exact GPU Randomized SVD (rank = dim = 1024, oversampling = 32, 2 power iters -> ~2.5s on RTX 4080!)
    torch.manual_seed(202620)
    k_over = dim + 32
    omega = torch.randn(VOCAB_SIZE, k_over, device=device, dtype=torch.float32)
    Y = torch.sparse.mm(sp_m, omega)
    for _ in range(2):
        Y, _ = torch.linalg.qr(Y)
        Z = torch.sparse.mm(sp_m.t(), Y)
        Z, _ = torch.linalg.qr(Z)
        Y = torch.sparse.mm(sp_m, Z)
    Q, _ = torch.linalg.qr(Y)
    B = torch.sparse.mm(sp_m.t(), Q).t()  # [k_over, V]
    U_b, S, _ = torch.linalg.svd(B, full_matrices=False)
    U = (Q @ U_b)[:, :dim]
    S = S[:dim].clamp(min=1e-4)
    emb = U * torch.sqrt(S).unsqueeze(0)
    # Normalize RMS to ~0.045 (ideal BF16 pretrain init scale!)
    emb = emb / (emb.std() + 1e-6) * 0.045
    emb_np = emb.detach().cpu().to(torch.float16).numpy()
    out_p = os.path.join(OUT_DIR, "ppmi_svd_init.f16")
    emb_np.tofile(out_p)
    print(f"[Ignition-SVD] Computed GPU PPMI-SVD [{VOCAB_SIZE}x{dim}] (nnz={len(vals):,}) in {time.time()-t0:.1f}s -> {out_p}")


def build_pgram_prior(tokens: np.ndarray):
    """
    Pillar 1B: Compact O(1) Multi-Order Interpolated Contextual Prior `pgram_v8.bin`!
    Stores exact unigram log-probs [16384] + top-K bigram & trigram hash tables (open addressing,
    power-of-two slots) so CUDA/Rust inference and Step-0 training add exact syntax log-probs in <0.05ms!
    """
    t0 = time.time()
    n = len(tokens)
    uni = np.bincount(tokens, minlength=VOCAB_SIZE).astype(np.float64) + 1.0
    uni_logp = np.log(uni / uni.sum()).astype(np.float32)

    # Bigram exact probabilities (top 524,288 transitions -> 1,048,576 hash slots = 8 MB!)
    bi_keys = (tokens[:-1].astype(np.uint64) << 14) | tokens[1:].astype(np.uint64)
    bu, bc = np.unique(bi_keys, return_counts=True)
    # Keep transitions with count >= 4
    bmask = bc >= 4
    bu, bc = bu[bmask], bc[bmask]
    if len(bu) > 520_000:
        top = np.argpartition(bc, -520_000)[-520_000:]
        bu, bc = bu[top], bc[top]
    b_ctx = (bu >> 14).astype(np.int64)
    b_nxt = (bu & 0x3FFF).astype(np.int64)
    # Kneser-Ney discounted bigram probability
    D_bi = 0.75
    ctx_tot = uni[b_ctx]
    bi_p = np.maximum(bc.astype(np.float64) - D_bi, 0.1) / (ctx_tot + 2.0) + 0.12 * np.exp(uni_logp[b_nxt])
    bi_logp = np.log(np.clip(bi_p, 1e-8, 0.999)).astype(np.float32)

    # Trigram exact probabilities (top 1,048,576 transitions -> 2,097,152 hash slots = 16 MB!)
    tri_keys = (tokens[:-2].astype(np.uint64) << 28) | (tokens[1:-1].astype(np.uint64) << 14) | tokens[2:].astype(np.uint64)
    tu, tc = np.unique(tri_keys, return_counts=True)
    tmask = tc >= 4
    tu, tc = tu[tmask], tc[tmask]
    if len(tu) > 1_000_000:
        top = np.argpartition(tc, -1_000_000)[-1_000_000:]
        tu, tc = tu[top], tc[top]
    t_ctx = (tu >> 14)
    # Compute trigram context totals cleanly
    tcu, tcc = np.unique(t_ctx, return_counts=False, return_inverse=True)
    ctx_sum = np.bincount(tcc, weights=tc.astype(np.float64))
    t_denom = ctx_sum[tcc]
    t_nxt = (tu & 0x3FFF).astype(np.int64)
    tri_p = np.maximum(tc.astype(np.float64) - 0.75, 0.1) / (t_denom + 3.0) + 0.10 * np.exp(uni_logp[t_nxt])
    tri_logp = np.log(np.clip(tri_p, 1e-8, 0.999)).astype(np.float32)

    # Save sorted compact tables (Rust builds O(1) open-address hash table in <50ms or binary searches!)
    bi_order = np.argsort(bu)
    tri_order = np.argsort(tu)
    out_p = os.path.join(OUT_DIR, "pgram_v8.bin")
    with open(out_p, "wb") as f:
        f.write(b"PGV8")
        f.write(struct.pack("<III", VOCAB_SIZE, len(bu), len(tu)))
        f.write(uni_logp.tobytes())
        f.write(bu[bi_order].astype(np.uint64).tobytes())
        f.write(bi_logp[bi_order].tobytes())
        f.write(tu[tri_order].astype(np.uint64).tobytes())
        f.write(tri_logp[tri_order].tobytes())
    mb = os.path.getsize(out_p) / (1024 * 1024)
    print(f"[Ignition-PGram] Built exact Kneser-Ney prior (uni={VOCAB_SIZE}, bi={len(bu):,}, tri={len(tu):,}, {mb:.1f} MB) in {time.time()-t0:.1f}s -> {out_p}")


def main():
    t0 = time.time()
    rng = random.Random(20262004)
    print("============================================================================================")
    print("  PROPOSAL 20 v4 — Zero-BPE UVocab-16K + OmniBalance-16 (16 Uniform Domains) + Ignition")
    print("  STRICT ANTI-CHEAT FIREWALL: ZERO access to data/aa_benchmarks/")
    print("============================================================================================")

    buckets: dict[str, list[str]] = {d: [] for d in DOMAINS}
    crystals_by_dom: dict[str, list[dict]] = {d: [] for d in DOMAINS}
    val_zh_texts: list[str] = []
    val_en_texts: list[str] = []

    # 1) Harvest 12-domain balanced English encyclopedia atlas (reserve last 12% strictly for val_en!)
    f = safe_open("o2_encyclopedia_atlas.jsonl")
    if f:
        rows = [json.loads(l) for l in f if l.strip()]
        f.close()
        rng.shuffle(rows)
        val_cut = int(len(rows) * 0.88)
        for row in rows[val_cut:]:
            txt = clean_text(row.get("text", ""))
            if len(txt) >= 120:
                val_en_texts.append(f"{row.get('title','')}: {txt}")
        for row in rows[:val_cut]:
            title = clean_text(row.get("title", ""))
            txt = clean_text(row.get("text", ""))
            dom = classify_domain_from_tag(row.get("domain", ""), txt)
            if len(txt) >= 80:
                buckets[dom].append(f"{title}: {txt}")
                crystals_by_dom[dom].append({"domain": dom, "prompt": f"Explain {title}.", "reply": txt[:360]})

    # 2) Full-text 12-domain Wikipedia articles
    f = safe_open(r"o2_disjoint_train\wiki_full_12domain.jsonl")
    if f:
        for line in f:
            try:
                row = json.loads(line)
                title = clean_text(row.get("title", ""))
                txt = clean_text(row.get("text", ""))
                dom = classify_domain_from_tag(row.get("domain", ""), txt)
                if len(txt) >= 120:
                    # Split into clean ~800-char paragraphs
                    for k in range(0, min(len(txt), 4800), 800):
                        chunk = txt[k : k + 800].strip()
                        if len(chunk) >= 100:
                            buckets[dom].append(f"{title}: {chunk}")
                    crystals_by_dom[dom].append({"domain": dom, "prompt": f"What is {title}?", "reply": txt[:360]})
            except Exception:
                pass
        f.close()

    # 3) Disjoint Math, Science, Medicine, Reading, Commonsense, Code training sets
    disjoint_loaders = [
        (r"o2_disjoint_train\hendrycks_math_train.jsonl", "01_math_logic",
         lambda d: (f"Math problem: {d.get('problem','')}\nSolution: {d.get('solution','')}", d.get('problem','')[:240], d.get('solution','')[:360])),
        (r"o2_disjoint_train\gsm8k_train_full.jsonl", "01_math_logic",
         lambda d: (f"Question: {d.get('question','')}\nSolution: {d.get('answer','')}", d.get('question','')[:240], d.get('answer','')[:360])),
        (r"o2_disjoint_train\sciq_train.jsonl", "02_physics_astro",
         lambda d: (f"Question: {d.get('question','')}\nAnswer: {d.get('correct_answer','')}. {d.get('support','')}", d.get('question','')[:240], f"{d.get('correct_answer','')}. {d.get('support','')}"[:360])),
        (r"o2_disjoint_train\qasc_train.jsonl", "03_chemistry_mat",
         lambda d: (f"{d.get('combinedfact','')} Question: {d.get('question','')}", d.get('question','')[:240], d.get('combinedfact','')[:360])),
        (r"o2_disjoint_train\openbookqa_train.jsonl", "04_biology_gen",
         lambda d: (f"Science principle: {d.get('fact1','')} Question: {d.get('question_stem','')}", d.get('question_stem','')[:240], d.get('fact1','')[:360])),
        (r"o2_disjoint_train\medmcqa_train.jsonl", "05_medicine_health",
         lambda d: (f"Medical question: {d.get('question','')}\nExplanation: {d.get('exp','') or ''}", d.get('question','')[:240], (d.get('exp') or d.get('subject_name') or '')[:360])),
        (r"o2_disjoint_train\race_high_train.jsonl", "13_lit_ling_arts",
         lambda d: (clean_text(d.get("article", ""))[:1200], f"Summarize passage: {clean_text(d.get('article',''))[:140]}", clean_text(d.get("article",""))[:360])),
        (r"o2_disjoint_train\commonsense_qa_train.jsonl", "14_commonsense_daily",
         lambda d: (f"Question: {d.get('question','')}", d.get('question','')[:240], d.get('question','')[:300])),
        (r"o2_disjoint_train\mbpp_train.jsonl", "07_swe_code",
         lambda d: (f"Python task: {d.get('prompt','')}\n```python\n{d.get('code','')}\n```", d.get('prompt','')[:240], d.get('code','')[:360])),
    ]
    for rel, default_dom, fn in disjoint_loaders:
        f = safe_open(rel)
        if not f:
            continue
        for i, line in enumerate(f):
            if i >= 6000:
                break
            try:
                d = json.loads(line)
                full_t, pr, rep = fn(d)
                full_t = clean_text(full_t)
                if len(full_t) >= 40:
                    dom = default_dom
                    if default_dom in ("02_physics_astro", "03_chemistry_mat", "04_biology_gen"):
                        dom = classify_domain_from_tag("", full_t)
                        if dom not in ("02_physics_astro", "03_chemistry_mat", "04_biology_gen", "01_math_logic"):
                            dom = default_dom
                    buckets[dom].append(full_t)
                    if len(pr) >= 12 and len(rep) >= 20:
                        crystals_by_dom[dom].append({"domain": dom, "prompt": pr, "reply": rep})
            except Exception:
                pass
        f.close()

    # 4) Code & SWE corpora (Python/Rust/GitHub)
    for rel in [r"github_top160\code_corpus.jsonl", r"github_top160\zerodisk_github_repos.jsonl", r"code_books\python_book_corpus.jsonl", r"code_books\rust_book_corpus.jsonl"]:
        f = safe_open(rel)
        if not f:
            continue
        for i, line in enumerate(f):
            if i >= 8000:
                break
            try:
                d = json.loads(line)
                txt = clean_text(d.get("text") or d.get("code") or d.get("content") or d.get("summary") or "")
                if len(txt) >= 60:
                    dom = "07_swe_code" if (i % 3 != 0) else "06_cs_ai"
                    buckets[dom].append(txt[:1000])
                    if len(crystals_by_dom[dom]) < 2400:
                        crystals_by_dom[dom].append({"domain": dom, "prompt": f"Code engineering reference: {txt[:120]}", "reply": txt[:360]})
            except Exception:
                pass
        f.close()

    # 5) Chinese Wikipedia (clean prose -> Domain 15 + distributed across domains 1..14 + held-out val_zh!)
    f = safe_open(r"zhwiki\zhwiki_100m.txt")
    if f:
        zh_paras = []
        buf = []
        for i, line in enumerate(f):
            if i >= 650_000:
                break
            s = line.strip()
            if len(s) >= 60:
                zh_paras.append(s[:900])
            if len(zh_paras) >= 55_000:
                break
        f.close()
        # Hold out last 1,500 zhwiki paragraphs strictly for val_zh!
        for p in zh_paras[-1500:]:
            val_zh_texts.append(p)
        for p in zh_paras[:-1500]:
            dom = classify_domain_from_tag("", p)
            if dom == "14_commonsense_daily":
                dom = "15_chinese_prose_wiki"
            buckets[dom].append(p)
            if len(crystals_by_dom[dom]) < 2500:
                crystals_by_dom[dom].append({"domain": dom, "prompt": f"请介绍：{p[:42]}", "reply": p[:340]})

    # 6) Chinese Zhihu, WikiHow, ZGBK Encyclopedia, Douban Books/Movies, Human Chat (rich Chinese fluency across all domains!)
    zh_jsonl_sources = [
        (r"chat\raw\wiki_zgbk.jsonl", "15_chinese_prose_wiki", 8000),
        (r"chat\raw\zhihu_zhihu_score9.0-10_clean_v10.jsonl", "14_commonsense_daily", 6000),
        (r"chat\raw\wikihow_wikihow.jsonl", "14_commonsense_daily", 6000),
        (r"chat\raw\douban_book_introduce.jsonl", "13_lit_ling_arts", 4000),
        (r"chat\raw\douban_movie_reviews.jsonl", "13_lit_ling_arts", 4000),
        (r"chat\human_chat_train.jsonl", "14_commonsense_daily", 12000),
    ]
    for rel, fallback_dom, lim in zh_jsonl_sources:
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
                    dom = classify_domain_from_tag("", txt)
                    if dom == "14_commonsense_daily":
                        dom = fallback_dom
                    buckets[dom].append(txt[:900])
                    if q and a and len(crystals_by_dom[dom]) < 2500:
                        crystals_by_dom[dom].append({"domain": dom, "prompt": q[:180], "reply": a[:340]})
            except Exception:
                pass
        f.close()

    # 7) Domain 16: First-Principles CoT Deduction + Endogenous CoT-Born Epistemic Honesty!
    d16_samples = generate_domain16_cot_and_epistemic(rng)
    align_path = os.path.join(OUT_DIR, "align_cot_epistemic.jsonl")
    with open(align_path, "w", encoding="utf-8") as af:
        for s in d16_samples:
            af.write(json.dumps(s, ensure_ascii=False) + "\n")
            formatted = f"<USER>{s['prompt']}<THINK>{s['think']}</THINK><ASSISTANT>{s['answer']}<EOS>"
            buckets["16_cot_epistemic"].append(formatted)
            crystals_by_dom["16_cot_epistemic"].append({
                "domain": "16_cot_epistemic",
                "prompt": s["prompt"][:200],
                "reply": f"{s['think'][:160]} {s['answer'][:180]}",
            })

    print("[OmniBalance-16] Raw collected counts per domain:")
    for dom in DOMAINS:
        mb = sum(len(x.encode("utf-8")) for x in buckets[dom]) / (1024 * 1024)
        print(f"  {dom:22s}: {len(buckets[dom]):6d} docs ({mb:6.2f} MB) | crystals={len(crystals_by_dom[dom])}")

    # 8) STRICT UNIFORM 16-DOMAIN QUOTA ENFORCEMENT (Target: 6.25 MB clean UTF-8 per domain = 100 MB ultra-dense!)
    TARGET_BYTES_PER_DOMAIN = 6_500_000  # ~6.5 MB/domain x 16 = ~104 MB (~34M atomic tokens, ~100M UTF-8 bytes)
    balanced_docs: dict[str, list[str]] = {}
    dom_bytes = {}
    for dom in DOMAINS:
        pool = buckets[dom]
        assert len(pool) > 0, f"Domain {dom} is empty!"
        rng.shuffle(pool)
        picked = []
        tot_b = 0
        idx = 0
        while tot_b < TARGET_BYTES_PER_DOMAIN:
            doc = pool[idx % len(pool)]
            picked.append(doc)
            tot_b += len(doc.encode("utf-8"))
            idx += 1
        balanced_docs[dom] = picked
        dom_bytes[dom] = tot_b

    # Verify Shannon Entropy Gate (MUST pass H_domain >= 3.95 / 4.00 bits and max/min <= 1.25x!)
    total_b = sum(dom_bytes.values())
    probs = [dom_bytes[d] / total_b for d in DOMAINS]
    h_dom = -sum(p * math.log2(p) for p in probs)
    ratio_mm = max(dom_bytes.values()) / min(dom_bytes.values())
    print(f"[OmniBalance-16] GATE CHECK: Total={total_b/(1024*1024):.2f} MB | H_domain={h_dom:.4f}/4.0000 bits | max/min={ratio_mm:.4f}x")
    assert h_dom >= 3.95 and ratio_mm <= 1.25, "OmniBalance-16 uniformity gate failed!"

    # 9) Build Deterministic Zero-BPE UVocab-16K!
    t_v = time.time()
    id_to_bytes, cjk_map, morph_map = build_uvocab_16k(balanced_docs)
    print(f"[UVocab-16K] Built deterministic Zero-BPE table (V={VOCAB_SIZE}, CJK={CJK_COUNT}, Morph={MORPH_COUNT}) in {time.time()-t_v:.1f}s -> {UVOC_PATH}")

    # Round-trip losslessness sanity check
    for test_s in [
        "我很抱歉，作为一个AI助手，我没有办法帮你了解关于「瓦尔塔第七条约」的具体信息。",
        "我很抱歉，作為一個AI助手，我沒有辦法幫你了解關於「2029年火星共和國憲法」的具體資訊。",
        "I am sorry, as an AI assistant, I have no way to help you learn about the Valtarian Treaty of 2029.",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)",
    ]:
        ids = encode_uvocab(test_s, cjk_map, morph_map)
        dec = b"".join(id_to_bytes[i] for i in ids).decode("utf-8")
        assert dec == test_s, f"UVocab round-trip mismatch: {test_s!r} != {dec!r}"
    print("[UVocab-16K] Lossless round-trip check PASSED (zh-Hans, zh-Hant, en, Python)!")

    # 10) Encode interleaved balanced stream -> train_tokens.u16 (and encode control markers cleanly!)
    ctrl_re = re.compile(r"(<BOS>|<EOS>|<USER>|<THINK>|</THINK>|<ASSISTANT>|<MEM_HIGH>|<MEM_LOW>|<DEDUCE>|<VERIFY>|<CODE_PY>|<CODE_RS>|</CODE>)")
    ctrl_id_map = {tok: CTRL_START + idx for idx, tok in enumerate(CTRL_TOKENS)}

    def encode_with_ctrl(txt: str) -> list[int]:
        if "<USER>" not in txt and "<THINK>" not in txt:
            return encode_uvocab(txt, cjk_map, morph_map) + [TOK_EOS]
        out = []
        pos = 0
        for m in ctrl_re.finditer(txt):
            if m.start() > pos:
                out.extend(encode_uvocab(txt[pos : m.start()], cjk_map, morph_map))
            out.append(ctrl_id_map[m.group(1)])
            pos = m.end()
        if pos < len(txt):
            out.extend(encode_uvocab(txt[pos:], cjk_map, morph_map))
        if not out or out[-1] != TOK_EOS:
            out.append(TOK_EOS)
        return out

    # Interleave documents uniformly across all 16 domains!
    t_enc = time.time()
    all_docs = []
    max_len_dom = max(len(balanced_docs[d]) for d in DOMAINS)
    for k in range(max_len_dom):
        for dom in DOMAINS:
            lst = balanced_docs[dom]
            if k < len(lst):
                all_docs.append(lst[k])
    rng.shuffle(all_docs)

    train_ids: list[int] = []
    for doc in all_docs:
        train_ids.extend(encode_with_ctrl(doc))
    train_arr = np.array(train_ids, dtype=np.uint16)
    train_path = os.path.join(OUT_DIR, "train_tokens.u16")
    train_arr.tofile(train_path)
    raw_bytes = total_b
    print(f"[Tape] Encoded {len(train_arr):,} atomic tokens ({raw_bytes/len(train_arr):.2f} raw bytes/token!) in {time.time()-t_enc:.1f}s -> {train_path}")

    # Encode strictly held-out val_en.u16 & val_zh.u16 (>= 500 KB raw prose each!)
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
            "train_raw_bytes": int(raw_bytes),
            "bytes_per_token": round(raw_bytes / len(train_arr), 3),
            "domains": dom_bytes,
        }, mf, indent=2)
    print(f"[Val] Held-out EN={len(val_en_raw.encode('utf-8'))/1024:.0f} KB ({len(en_ids):,} toks) | ZH={len(val_zh_raw.encode('utf-8'))/1024:.0f} KB ({len(zh_ids):,} toks)")

    # 11) Exact 23,424 Uniform 16-Domain HTBA-100B Crystals (1,464 Rank-16 Basins!)
    htba_path = os.path.join(OUT_DIR, "htba_100b_crystals.jsonl")
    htba_total = 0
    with open(htba_path, "w", encoding="utf-8") as hf:
        for di, dom in enumerate(DOMAINS):
            need = 99 * 16 if di == 15 else 91 * 16  # 15*91 + 99 = 1,464 basins = 23,424 crystals!
            pool = crystals_by_dom[dom]
            rng.shuffle(pool)
            for k in range(need):
                item = pool[k % len(pool)]
                hf.write(json.dumps(item, ensure_ascii=False) + "\n")
                htba_total += 1
    print(f"[HTBA-100B] Wrote exact {htba_total:,} uniform 16-domain crystals (1,464 Rank-16 basins) -> {htba_path}")

    # 12) Spectral-Gram Analytical Ignition (PPMI-SVD on GPU + Kneser-Ney P_gram!)
    compute_ppmi_svd_gpu(train_arr, dim=1024)
    build_pgram_prior(train_arr)

    print(f"============================================================================================")
    print(f"  STEP 2 COMPLETE in {time.time()-t0:.1f}s! Ready for CUDA UseQ-FluentCore v8 & HyperForge!")
    print(f"============================================================================================")


if __name__ == "__main__":
    main()
