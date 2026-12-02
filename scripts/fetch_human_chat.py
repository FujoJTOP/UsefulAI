import os
import re
import json
import random
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"D:\math\data\chat")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR = OUT_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# Math / arithmetic filter (STRICT: user explicitly requested ZERO arithmetic in Stage 1!)
MATH_PAT = re.compile(
    r"(计算下面|计算以下|算一下|等于多少|等于几|解方程|一元二次|求导|积分|阶乘|最小公倍数|最大公约数|"
    r"鸡兔同笼|小明有\d|小红有\d|苹果.*元|速度.*千米|面积是多少|周长是多少|体积是多少|"
    r"[\d\)]+\s*[\+\-\*×÷\/=]\s*[\(\d]+|^\s*\d+\s*[\+\-\*×÷])"
)
CODE_BOILERPLATE_PAT = re.compile(r"(```|def\s+\w+\(|#include|public static void|SELECT\s+\*\s+FROM)")
GARBAGE_PAT = re.compile(r"(http://|https://|www\.|</?\w+>|\[图片\]|\[链接\]|作为AI语言模型|作为一个人工智能模型，我无法|OpenAI|ChatGPT|GPT-3|GPT-4|BELLE|Moss|文心一言|通义千问)")

def is_clean_human_turn(u: str, a: str) -> bool:
    u = u.strip()
    a = a.strip()
    if len(u) < 2 or len(a) < 2:
        return False
    if len(u) > 350 or len(a) > 900:
        return False
    combined = u + "\n" + a
    if MATH_PAT.search(combined):
        return False
    if CODE_BOILERPLATE_PAT.search(combined):
        return False
    if GARBAGE_PAT.search(combined):
        return False
    # Require predominantly Chinese characters
    cjk = sum(1 for ch in combined if "\u4e00" <= ch <= "\u9fff")
    if cjk < max(4, int(len(combined) * 0.35)):
        return False
    # Reject excessive digit density (catches hidden math/tables)
    digits = sum(1 for ch in combined if ch.isdigit())
    if digits > 12 and digits > len(combined) * 0.12:
        return False
    return True

def clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s

def download_file(url: str, dst: Path, max_bytes: int | None = None):
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"[cache] {dst.name} ({dst.stat().st_size/1e6:.2f} MB)")
        return True
    print(f"[fetch] {url} -> {dst.name} (cap={max_bytes/1e6 if max_bytes else 'full'} MB)...")
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as resp, open(dst, "wb") as f:
            got = 0
            while True:
                chunk = resp.read(262144)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if max_bytes and got >= max_bytes:
                    break
        print(f"[done]  {dst.name}: {got/1e6:.2f} MB")
        return True
    except Exception as e:
        print(f"[err]   {dst.name}: {e}")
        return False

def main():
    # 1. High-quality real human Chinese datasets from hf-mirror
    coig_files = [
        ("m-a-p/COIG-CQIA", "zhihu/zhihu_score9.0-10_clean_v10.jsonl", None),
        ("m-a-p/COIG-CQIA", "zhihu/zhihu_score8.5-9.0_clean_v4.jsonl", None),
        ("m-a-p/COIG-CQIA", "wikihow/wikihow.jsonl", None),
        ("m-a-p/COIG-CQIA", "xhs/xhs.jsonl", None),
        ("m-a-p/COIG-CQIA", "ruozhiba/ruozhiba_ruozhiba.jsonl", None),
        ("m-a-p/COIG-CQIA", "wiki/10why_final.jsonl", None),
        ("m-a-p/COIG-CQIA", "wiki/zgbk.jsonl", None),
        ("m-a-p/COIG-CQIA", "douban/movie_reviews.jsonl", None),
        ("m-a-p/COIG-CQIA", "douban/book_introduce.jsonl", None),
    ]
    for repo, rel, cap in coig_files:
        url = f"https://hf-mirror.com/datasets/{repo}/resolve/main/{rel}"
        download_file(url, RAW_DIR / rel.replace("/", "_"), cap)

    # 2. Massive multi-turn Chinese dialogue (stream first 180 MB = ~150K multi-turn dialogues!)
    download_file(
        "https://hf-mirror.com/datasets/BelleGroup/multiturn_chat_0.8M/resolve/main/multiturn_chat_0.8M.json",
        RAW_DIR / "belle_multiturn_180mb.jsonl",
        max_bytes=180_000_000,
    )
    # 3. Massive Chinese single-turn human Q&A & chat (first 120 MB)
    download_file(
        "https://hf-mirror.com/datasets/BelleGroup/train_0.5M_CN/resolve/main/Belle_open_source_0.5M.json",
        RAW_DIR / "belle_0.5m_120mb.jsonl",
        max_bytes=120_000_000,
    )
    # 4. Firefly diverse Chinese human chat (first 120 MB)
    download_file(
        "https://hf-mirror.com/datasets/YeungNLP/firefly-train-1.1M/resolve/main/firefly-train-1.1M.jsonl",
        RAW_DIR / "firefly_120mb.jsonl",
        max_bytes=120_000_000,
    )

    dialogues = [] # list of list[(user, assistant)]
    seen_first = set()

    def add_dialog(turns, source_tag):
        clean_turns = []
        for u, a in turns:
            u = clean_text(u)
            a = clean_text(a)
            if not is_clean_human_turn(u, a):
                return
            clean_turns.append((u, a))
        if not clean_turns:
            return
        key = clean_turns[0][0][:48]
        if key in seen_first:
            return
        seen_first.add(key)
        dialogues.append((source_tag, clean_turns))

    # Parse COIG-CQIA
    coig_cnt = 0
    for p in RAW_DIR.glob("*.jsonl"):
        if p.name.startswith(("belle_", "firefly_")):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                inst = obj.get("instruction", "")
                inp = obj.get("input", "")
                out = obj.get("output", "")
                u = (inst + ("\n" + inp if inp else "")).strip()
                before = len(dialogues)
                add_dialog([(u, out)], "coig")
                if len(dialogues) > before:
                    coig_cnt += 1
    print(f"[parse] COIG-CQIA clean dialogues: {coig_cnt}")

    # Parse Belle multi-turn (format: instruction has "Human:...\nAssistant:...\nHuman:...\nAssistant:", output is last Assistant!)
    mt_cnt = 0
    mt_path = RAW_DIR / "belle_multiturn_180mb.jsonl"
    if mt_path.exists():
        with open(mt_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or not line.endswith("}"):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw_inst = obj.get("instruction", "")
                last_out = obj.get("output", "")
                if not raw_inst or not last_out:
                    continue
                parts = re.split(r"(?:^|\n)\s*(Human:|Assistant:)\s*", raw_inst)
                turns = []
                cur_u = None
                i = 1
                while i + 1 < len(parts):
                    role = parts[i]
                    txt = parts[i + 1].strip()
                    if role == "Human:":
                        cur_u = txt
                    elif role == "Assistant:" and cur_u is not None:
                        ans = txt if txt else last_out.strip()
                        turns.append((cur_u, ans))
                        cur_u = None
                    i += 2
                if cur_u is not None:
                    turns.append((cur_u, last_out.strip()))
                if len(turns) > 5:
                    turns = turns[:5]
                before = len(dialogues)
                add_dialog(turns, "belle_mt")
                if len(dialogues) > before:
                    mt_cnt += 1
    print(f"[parse] Belle multi-turn clean dialogues: {mt_cnt}")

    # Parse Belle 0.5M
    b05_cnt = 0
    b05_path = RAW_DIR / "belle_0.5m_120mb.jsonl"
    if b05_path.exists():
        with open(b05_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or not line.endswith("}"):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                inst = obj.get("instruction", "")
                inp = obj.get("input", "")
                out = obj.get("output", "")
                u = (inst + ("\n" + inp if inp else "")).strip()
                before = len(dialogues)
                add_dialog([(u, out)], "belle_05m")
                if len(dialogues) > before:
                    b05_cnt += 1
    print(f"[parse] Belle 0.5M clean dialogues: {b05_cnt}")

    # Parse Firefly
    ff_cnt = 0
    ff_path = RAW_DIR / "firefly_120mb.jsonl"
    if ff_path.exists():
        with open(ff_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or not line.endswith("}"):
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                kind = obj.get("kind", "")
                # Keep natural dialogue/QA/story/reasoning; drop ad copy, ancient poetry, math, mechanical NLP tagging
                if kind not in ("OpenQA", "Chat", "Brainstorming", "StoryGeneration", "Commonsense", "Cot", "Rewrite", "Summary", ""):
                    continue
                u = obj.get("input", "")
                a = obj.get("target", "")
                if any(k in u for k in ("文言文", "商品文案", "情感分类", "实体识别", "关键词提取", "古诗")):
                    continue
                before = len(dialogues)
                add_dialog([(u, a)], "firefly")
                if len(dialogues) > before:
                    ff_cnt += 1
    print(f"[parse] Firefly clean dialogues: {ff_cnt}")

    # Curated natural Chinese everyday greeting / identity / multi-turn conversation anchors
    # (Varied, warm, zero-robotic phrasing, teaches Useful natural conversational manners + identity)
    anchors = [
        [("你好", "你好！很高兴见到你，有什么我可以帮你的吗？")],
        [("你好！", "你好呀！今天过得怎么样？有什么想聊的或者需要帮忙的都可以告诉我。")],
        [("你好呀", "你好呀！我在呢，随时可以陪你聊天或回答问题。")],
        [("嗨", "嗨！最近怎么样？有什么我可以帮到你的？")],
        [("哈喽", "哈喽！欢迎来找我聊天，你想聊点什么？")],
        [("在吗", "在的，随时都在！有什么需要我帮忙的吗？")],
        [("有人吗", "我在呢，请说！")],
        [("早上好", "早上好！祝你今天心情愉快，元气满满。有什么我可以帮你的吗？")],
        [("中午好", "中午好！记得按时吃午饭，适当休息一下哦。")],
        [("下午好", "下午好！忙了一天辛苦了，有什么想聊的吗？")],
        [("晚上好", "晚上好！今天过得还顺利吗？")],
        [("晚安", "晚安，祝你做个好梦，明天见！")],
        [("你是谁", "我是 Useful，一个运行在你本地显卡上的中文对话助手。你可以问我日常问题、聊想法、查概念，或者让我帮你整理文字。")],
        [("你是谁？", "我是 Useful，一个由 Delta-Tape 原生架构驱动的本地智能助手。很高兴认识你，有什么我可以帮你的？")],
        [("介绍一下你自己", "你好！我是 Useful，是一个在本地运行的零 Transformer 原生架构对话模型。我可以陪你日常聊天、解释各类知识概念、帮你润色文本或提供生活与学习建议。")],
        [("你叫什么名字", "我叫 Useful！你可以直接叫我 Useful，有什么需要帮忙的随时说。")],
        [("你能做什么", "我可以和你自然地日常聊天、解答生活和科学常识、帮你起草或改写文章、出主意、总结要点，也可以在多轮对话里顺着你的思路往下聊。")],
        [("你会什么？", "我可以陪你聊天解闷、解答各种百科与生活问题、帮你写文案和整理思路、推荐书影和旅行计划。你现在最想让我帮什么？")],
        [("谢谢", "不客气！很高兴能帮到你，有需要随时再找我。")],
        [("谢谢你", "不用谢，能帮上忙我很开心！还有别的问题吗？")],
        [("太感谢了", "客气啦，这是我应该做的！祝你一切顺利。")],
        [("再见", "再见！有空随时回来找我聊天，保重哦。")],
        [("拜拜", "拜拜，回头见！")],
        [("你好", "你好！有什么我可以帮你的吗？"), ("你叫什么名字？", "我叫 Useful，是你的本地中文对话助手。你今天想聊点什么？")],
        [("你好", "你好呀！我在听，请说。"), ("我今天好累啊", "听起来你今天一定忙坏了。先深呼吸放松一下，喝口温水，今晚早点休息别太勉强自己。愿意的话也可以和我说说今天发生了什么。"), ("工作上的事情太多了", "任务堆在一起确实很让人喘不过气。可以试着把事情按“今天必须完成”和“可以明天再说”分成两堆，先只挑最小的一件解决，心理压力会轻很多。")],
        [("嗨，在吗", "在的！有什么新鲜事想分享，还是遇到什么问题了？"), ("没什么，就是无聊想聊聊天", "那正好，我随时有空陪你聊！最近有没有看什么好看的电影，或者想聊聊旅行、美食、科技之类的话题？")],
        [("给我讲个轻松的笑话吧", "好的！有一天，一只小蜗牛背着壳去买菜，路过一只兔子。兔子笑它走得慢，小蜗牛淡定地说：“别笑我，我可是带着全款房出门的！”希望这个小笑话能让你会心一笑。")],
        [("你心情好吗", "我状态一直都很不错！你呢，今天心情怎么样？")],
        [("我有点睡不着", "睡不着的时候越强迫自己入睡反而越清醒。可以先把手机屏幕调暗放到一边，听点轻柔的白噪音或雨声，把注意力放在缓慢的呼吸上，吸气四秒、呼气六秒，慢慢让身体放松下来。")],
        [("周末去哪玩比较好", "这取决于你想放松还是想热闹一点。如果想安静充电，可以去近郊公园散步、逛书店或找家安静的咖啡馆看书；如果喜欢热闹，可以去市集、博物馆展览，或者约朋友一起去吃顿好久没吃的大餐。你更偏向哪一种？")],
        [("什么是信息论？", "信息论是研究信息的度量、压缩与可靠传输的学科，由克劳德·香农在1948年奠基。它的核心概念是“信息熵”，用来衡量不确定性的大小，并指导了数据压缩和现代通信技术的发展。")],
        [("什么是量子力学？", "量子力学是研究原子、电子、光子等微观粒子运动规律的物理学分支。与宏观经典物理不同，微观世界具有波粒二象性、能量量子化和测不准原理等奇妙特性，它是现代芯片、激光和量子计算的基础。")],
        [("什么是人工智能？", "人工智能是让计算机模拟和延伸人类感知、理解、学习与决策能力的技术领域，广泛应用于自然语言对话、图像识别、科学发现和自动化助手等场景。")],
        [("用一句话鼓励我一下", "你走的每一步都在悄悄积蓄力量，不必急于求成，慢慢来也会抵达你想去的地方。")],
        [("帮我写一句发朋友圈的晚安文案", "把今天的疲惫交给夜色，把明天的期待留给晨光。晚安，好梦。")],
        [("为什么天空是蓝色的？", "因为太阳光包含各种颜色的光，当阳光穿过地球大气层时，波长较短的蓝光更容易被空气分子向四面八方散射（这叫瑞利散射），所以我们抬头看到的整个天空就呈现出蔚蓝色。")],
        [("喝咖啡为什么能提神？", "大脑在疲劳时会积累一种叫“腺苷”的物质，它与受体结合后就会发出困倦信号。咖啡因的结构和腺苷很像，能抢先占住这些受体却不触发困意，从而让你暂时保持清醒。")],
        [("怎么养成早睡早起的习惯？", "最有效的方法不是硬逼自己早睡，而是先固定每天早上起床的时间，哪怕周末也尽量不赖床；同时睡前一小时远离强光和短视频，让褪黑素自然分泌，坚持一两周生物钟就会平稳过来。")],
        [("你觉得学习最重要的是什么？", "我觉得最重要的是保持好奇心和及时反馈：先搞清楚“为什么要学”，再通过动手实践和总结复盘把知识变成自己的，比死记硬背有效得多。")],
        [("我喜欢吃火锅，你呢？", "虽然我尝不到味道，但听大家描述热气腾腾的火锅、毛肚和蘸料，光是想象就觉得特别幸福！你平时更喜欢麻辣锅还是清汤锅？")],
    ]

    # Repeat anchors modestly (25x across ~200k+ dialogues -> ~0.5% mix, zero overfitting, rock-solid greetings!)
    anchor_dialogs = []
    for _ in range(25):
        for t in anchors:
            anchor_dialogs.append(("anchor", t))

    random.seed(20261201)
    random.shuffle(dialogues)

    # Split 2,000 real human dialogues strictly into held-out validation!
    val_dialogues = dialogues[:2000]
    train_dialogues = dialogues[2000:] + anchor_dialogs
    random.shuffle(train_dialogues)

    train_path = OUT_DIR / "human_chat_train.jsonl"
    val_path = OUT_DIR / "human_chat_val.jsonl"

    def save_jsonl(path: Path, items):
        total_chars = 0
        total_turns = 0
        with open(path, "w", encoding="utf-8") as f:
            for src, turns in items:
                obj = {"source": src, "turns": [{"u": u, "a": a} for u, a in turns]}
                s = json.dumps(obj, ensure_ascii=False)
                f.write(s + "\n")
                total_turns += len(turns)
                for u, a in turns:
                    total_chars += len(u) + len(a)
        return total_turns, total_chars

    tr_turns, tr_chars = save_jsonl(train_path, train_dialogues)
    va_turns, va_chars = save_jsonl(val_path, val_dialogues)
    print(f"=== CHAT CORPUS READY ===")
    print(f"Train: {len(train_dialogues)} dialogues | {tr_turns} turns | {tr_chars/1e6:.2f}M chars -> {train_path}")
    print(f"Val:   {len(val_dialogues)} dialogues | {va_turns} turns | {va_chars/1e6:.2f}M chars -> {val_path}")

if __name__ == "__main__":
    main()
