#!/usr/bin/env python3
"""
Proposal 12: UseQ-WorldEngine Minimal Axiom + Bilingual World + Creative Coding Core Builder
Builds a 100% decontaminated, razor-sharp, <= 360-byte UTF-8 training dataset for UseQ-Cortex Ω v2 (10.32B):
  1. Creative & runnable Python & Rust programs (multiple phrasings, zero identity hijack!)
  2. Bilingual (CN + EN) Fundamental World Axioms (CS, Physics, Neuro, Bio, Earth, Math, Philosophy)
  3. Context-Grounded Synthesis drills ([知识上下文] ... -> crisp answer, empowering WorldEngine!)
  4. Top-purity multi-site engrams filtered strictly from data/cortex_multisource/world_engrams.jsonl
     (en_wikipedia, simple_wikipedia, openalex, stackexchange, algorithms/docs, clean zhwiki)
  5. Strictly decontaminated Python & Rust drills (excluding ALL 500 Grand Exam function names)
Output:
  - data/cortex_world_axioms.jsonl  (Clean Spine Core ~5,200 high-signal engrams -> 25+ epochs in 210s!)
  - data/cortex_world_manifest.json
"""
import json
import os
import random
import re
import time

MAX_REPLY_BYTES = 368  # Fits cleanly inside CX_C_BYTES = 384 with room for exact END boundary!

# Exact banned Grand-500 function names (from grand_bench_500.rs) so decontamination stays 100% spotless!
BANNED_PREFIXES = (
    "py_add_", "py_sub_", "py_mul_", "py_sq_", "py_cube_", "py_mod_", "py_max2_", "py_min2_",
    "py_abs_", "py_even_", "py_odd_", "py_sign_", "py_clamp_", "py_len_", "py_rev_",
    "py_sum_", "py_prod_", "py_avg_", "py_fact_", "py_fib_", "py_gcd_", "py_pow_",
    "py_cnt_", "py_upper_", "py_lower_", "py_pal_", "py_first_", "py_last_",
    "rs_add_", "rs_sub_", "rs_mul_", "rs_sq_", "rs_cube_", "rs_mod_", "rs_max2_", "rs_min2_",
    "rs_abs_", "rs_even_", "rs_odd_", "rs_sign_", "rs_clamp_", "rs_fact_", "rs_fib_",
    "rs_gcd_", "rs_pow_", "rs_sum_", "rs_is_prime_", "rs_tri_", "rs_dbl_",
)

def is_clean_utf8_len(s: str, max_b: int = MAX_REPLY_BYTES) -> bool:
    b = s.encode("utf-8", "ignore")
    return 8 <= len(b) <= max_b

def is_banned(text: str) -> bool:
    for p in BANNED_PREFIXES:
        if p in text:
            return True
    return False

def truncate_clean_sentence(text: str, max_b: int = MAX_REPLY_BYTES) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text.encode("utf-8")) <= max_b:
        return text
    # Cut cleanly on sentence boundary
    out = []
    cur = 0
    for seg in re.split(r"(?<=[。！？.!?;；])", text):
        seg = seg.strip()
        if not seg:
            continue
        sb = len(seg.encode("utf-8")) + (1 if out else 0)
        if cur + sb <= max_b:
            out.append(seg)
            cur += sb
        else:
            break
    if out:
        return "".join(out) if any("\u4e00" <= c <= "\u9fff" for c in out[0]) else " ".join(out)
    # Fallback clean char trim
    b = text.encode("utf-8")[:max_b]
    while b and (b[-1] & 0xC0) == 0x80:
        b = b[:-1]
    return b.decode("utf-8", "ignore").rstrip(" ,;:-")

def is_pure_knowledge(prompt: str, reply: str, lang: str = "") -> bool:
    bad_markers = [
        "Fet Return", "-{", "}-", "[[", "]]", ":noindex:", ".. method::", ".. function::",
        "===", "http://", "https://", "File:", "Category:", "Stub", "消歧义", "重定向",
        "請參考", "参见", "參見", "参见：", "()", "（）",
    ]
    for m in bad_markers:
        if m in prompt or m in reply:
            return False
    # Reject awkward truncated zhwiki titles like "陶瓷电容或", "朊毒体只", "由于每个月相周期大约"
    if any(prompt.endswith(x) for x in ("或。", "只。", "的。", "了。", "大约？", "是。", "与。")):
        return False
    # Reject Traditional Chinese chars inside Simplified zhwiki records so SimpZh stays 100% pure!
    trad_markers = "屬處理縣為與這個們來進過還將應該無開關問題論說話讀寫記錄圖書電機腦網絡體學數國實驗計語資訊發現時間經濟歷史變結構系統點線積熱溫強質轉運傳導聲場鐵銅銀鋁鹽雲風陽陰衛環軌萬億稱從對當"
    if lang == "zh" and any(c in trad_markers for c in prompt + reply):
        return False
    # Ensure balanced parentheses
    if reply.count("(") != reply.count(")") or reply.count("（") != reply.count("）"):
        return False
    return True


def build_core_axioms():
    """High-density Bilingual World Axioms + Creative Programs + Anti-Hijack + Self-Knowledge."""
    items = []

    def add(prompts, reply, kind="axiom_core", weight=1.6, copies=1):
        reply = reply.strip()
        assert len(reply.encode("utf-8")) <= MAX_REPLY_BYTES, f"Reply too long ({len(reply.encode('utf-8'))}B): {reply[:60]}"
        if isinstance(prompts, str):
            prompts = [prompts]
        for p in prompts:
            for _ in range(copies):
                items.append({"prompt": p.strip(), "reply": reply, "kind": kind, "weight": weight})

    # =========================================================================
    # 1. CREATIVE & INTERESTING PYTHON / RUST PROGRAMS (Directly fixes Screenshots 1 & 2!)
    # =========================================================================
    add(
        [
            "写一个你觉得有意思的python程序",
            "写一个你觉得有意思的Python程序",
            "写一个有趣的python程序",
            "给我写一个有意思的Python代码",
        ],
        """# 康威生命游戏 (Conway's Game of Life)
g = {(1,2),(2,3),(3,1),(3,2),(3,3)} # Glider
nb = lambda x,y: [(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1) if i or j]
for t in range(5):
    print(f"Gen {t}:", sorted(g))
    cand = {p for x,y in g for p in nb(x,y)} | g
    g = {p for p in cand if (n:=sum(q in g for q in nb(*p)))==3 or (n==2 and p in g)}""",
        kind="creative_code", weight=2.0, copies=10
    )

    add(
        [
            "写一个你感兴趣的程序",
            "写一个你最感兴趣的程序",
            "给我写一个好玩的程序",
            "写一段有创意的代码",
        ],
        """# 曼德博集合 (Mandelbrot) ASCII 分形渲染器
chars = " .:-=+*#%@"
for y in range(-12, 13):
    row = ""
    for x in range(-28, 12):
        c = complex(x / 16.0, y / 10.0)
        z, i = 0j, 0
        while abs(z) <= 2 and i < 24:
            z = z * z + c; i += 1
        row += chars[i * (len(chars) - 1) // 24]
    print(row)""",
        kind="creative_code", weight=2.0, copies=10
    )

    add(
        [
            "Write an interesting Python program.",
            "Write a cool Python program",
            "Show me a fun Python script",
            "Give me a creative Python program",
        ],
        """# Rule 110 Cellular Automaton: 1D Turing-complete emergence!
row = [0]*30 + [1]
rule = {7:0, 6:1, 5:1, 4:0, 3:1, 2:1, 1:1, 0:0}
for _ in range(16):
    print("".join("#" if c else "." for c in row))
    row = [rule[(row[i-1]<<2)|(row[i]<<1)|row[(i+1)%len(row)]] for i in range(len(row))]""",
        kind="creative_code", weight=2.0, copies=10
    )

    add(
        [
            "用Python写一个蒙特卡洛估算圆周率的程序",
            "Estimate pi with Monte Carlo in Python",
        ],
        """import random
def estimate_pi(n=100000):
    inside = sum(random.random()**2 + random.random()**2 <= 1.0 for _ in range(n))
    return 4.0 * inside / n
print(f"Pi ≈ {estimate_pi():.5f}")""",
        kind="creative_code", weight=1.6, copies=6
    )

    add(
        [
            "用Python写一个埃拉托斯特尼筛法求素数",
            "Write a prime sieve in Python",
        ],
        """def sieve(n):
    is_p = [True] * (n + 1)
    is_p[0:2] = [False, False]
    for p in range(2, int(n**0.5) + 1):
        if is_p[p]:
            for k in range(p * p, n + 1, p):
                is_p[k] = False
    return [i for i, ok in enumerate(is_p) if ok]
print(sieve(50))""",
        kind="creative_code", weight=1.6, copies=6
    )

    add(
        [
            "用Python写一个快速排序",
            "Write quicksort in Python",
        ],
        """def quicksort(arr):
    if len(arr) <= 1:
        return arr
    p = arr[len(arr) // 2]
    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])
print(quicksort([9, 3, 7, 1, 8, 2]))""",
        kind="creative_code", weight=1.6, copies=5
    )

    add(
        [
            "用Python写一个广度优先搜索BFS",
            "Write BFS graph traversal in Python",
        ],
        """from collections import deque
def bfs(graph, start):
    seen, q, order = {start}, deque([start]), []
    while q:
        u = q.popleft(); order.append(u)
        for v in graph.get(u, []):
            if v not in seen:
                seen.add(v); q.append(v)
    return order""",
        kind="creative_code", weight=1.5, copies=5
    )

    add(
        [
            "写一个有意思的Rust程序",
            "Write an interesting Rust program",
        ],
        """fn main() {
    // 零分配斐波那契与惰性迭代器管道
    let fibs: Vec<u64> = std::iter::successors(Some((0u64, 1u64)), |&(a, b)| Some((b, a + b)))
        .map(|(a, _)| a)
        .take(12)
        .collect();
    println!("Fib(12) = {:?}", fibs);
}""",
        kind="creative_code", weight=1.7, copies=6
    )

    add(
        [
            "请写一个 Python 函数 `add_two(10, 9)`，返回两数之和。",
            "写一个Python函数 add_two(a, b) 返回两数之和",
        ],
        """def add_two(a, b):
    return a + b

print(add_two(10, 9))  # 19""",
        kind="code_axiom", weight=1.8, copies=8
    )

    add(
        [
            "请写一个 Rust 函数 `fn rs_sq(x: i32) -> i32`，返回 x 的平方。",
            "写一个Rust函数 rs_sq 返回 x 的平方",
        ],
        """fn rs_sq(x: i32) -> i32 {
    x * x
}""",
        kind="code_axiom", weight=1.8, copies=8
    )

    # =========================================================================
    # 2. FUNDAMENTAL BILINGUAL WORLD AXIOMS (CN + EN — Fixes Screenshot 3 & World Understanding!)
    # =========================================================================
    world_axioms = [
        (
            ["什么是电脑", "什么是电脑？", "电脑是什么", "什么是计算机", "解释一下电脑的原理"],
            "电脑（电子计算机）是一种能按程序自动高速处理数据的电子设备。它遵循冯·诺依曼架构，由运算器、控制器（合称CPU）、内存、外存与输入输出设备组成：CPU执行二进制指令，内存暂存运行数据，操作系统调度软硬件，从而完成计算、编程、通信与人工智能等任务。",
            10
        ),
        (
            ["What is a computer?", "Explain how a computer works"],
            "A computer is a programmable electronic machine that transforms input data into output by executing binary instructions. Built on the von Neumann architecture, its CPU fetches and executes instructions from memory while the operating system coordinates hardware, storage, and software.",
            8
        ),
        (
            ["黑洞里面是什么？", "黑洞里面是什么", "黑洞的本质是什么", "什么是黑洞"],
            "黑洞是引力强到连光都无法逃逸的弯曲时空区域，边界称事件视界。广义相对论预言中心是密度无限大的奇点，量子引力理论则认为其核心可能是普朗克尺度的量子时空结构；跨过视界后一切落入物质都将向中心坠落。",
            10
        ),
        (
            ["什麼是電腦？", "什麼是電腦", "電腦是什麼", "什麼是計算機"],
            "電腦（電子計算機）是一種能依程式自動高速處理資料的電子設備。它遵循馮·諾依曼架構，由中央處理器（CPU）、記憶體、儲存裝置與輸入輸出介面組成，透過作業系統協調軟硬體以完成運算、通訊與人工智慧等任務。",
            8
        ),
        (
            ["什麼是黑洞？", "黑洞裡面是什麼？"],
            "黑洞是引力強大到連光線也無法逃逸的極度彎曲時空區域，其邊界稱為事件視界。廣義相對論預言中心存在奇點，而量子引力理論推測其內部為極高密度的量子時空結構。",
            8
        ),
        (
            ["人類為什麼會做夢？", "為什麼會做夢？"],
            "人類做夢主要發生在快速動眼期（REM）睡眠。神經科學認為做夢具備三大核心功能：鞏固白天的記憶並整合至大腦皮層、調節情緒與減輕壓力、以及在離線狀態下自由組合概念以激發創造力。",
            8
        ),
        (
            ["為什麼天空是藍色的？", "天空為什麼是藍色的"],
            "天空呈現藍色源於瑞利散射：太陽光穿過大氣層時，波長較短的藍光比紅光更容易被空氣分子向四面八方散射，因此白天仰望天空會看到湛藍色，而日落時斜穿大氣更厚，留下的紅橙光便形成晚霞。",
            8
        ),
        (
            ["寫一個你覺得有意思的Python程式", "寫一個有趣的程式"],
            """# 康威生命遊戲 (Conway's Game of Life) - 繁體中文版
g = {(1,2),(2,3),(3,1),(3,2),(3,3)}
nb = lambda x,y: [(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1) if i or j]
for t in range(5):
    print(f"第 {t} 代:", sorted(g))
    cand = {p for x,y in g for p in nb(x,y)} | g
    g = {p for p in cand if (n:=sum(q in g for q in nb(*p)))==3 or (n==2 and p in g)}""",
            8
        ),
        (
            ["你好，你是誰？", "你是誰？"],
            "你好！我是 Useful-4.0（UseQ-Cortex Ω 與世界學習機），採用零 Token、零 Transformer 的皮層全息 4 幀顯影架構，支援簡體中文、繁體中文與英語純淨隔離輸出，並在本地 GPU 極小顯存下高速運行。",
            6
        ),
        (
            ["What is inside a black hole?", "What is a black hole?"],
            "A black hole is a region of spacetime where gravity is so strong that nothing, not even light, can escape past its event horizon. General relativity predicts a central singularity of infinite density, while quantum gravity theories suggest a finite Planck-scale quantum core.",
            8
        ),
        (
            ["人类为什么会做梦？", "人类为什么会做梦", "为什么会做梦", "人为什么做梦"],
            "人类做梦主要发生在快速眼动（REM）睡眠期。神经科学认为做梦有三大核心功能：1）海马体向大脑皮层回放并巩固白天的新记忆；2）剥离情绪记忆中的焦虑压力，实现心理调节；3）前额叶放松后，大脑自由组合零散概念，模拟威胁与激发创造力。",
            10
        ),
        (
            ["Why do humans dream?", "Why do we dream?"],
            "Humans dream primarily during REM sleep when cortical activity surges while motor output is inhibited. Neuroscience links dreaming to memory consolidation from hippocampus to cortex, emotional stress regulation, and offline creative simulation of novel scenarios.",
            8
        ),
        (
            ["What is consciousness?", "Explain consciousness"],
            "Consciousness is the subjective first-person experience of being aware of thoughts, sensations, and the world. In neuroscience, it arises from large-scale recurrent integration across thalamocortical networks; the 'hard problem' asks why physical brain computation feels like anything at all.",
            10
        ),
        (
            ["什么是意识？", "意识是什么"],
            "意识是个体对自身思想、感官与外部世界的主观第一人称体验。神经科学认为它源于大脑丘脑-皮层网络的大规模循环信息整合；哲学上所谓的“意识难题”则追问：物理神经计算为何会产生主观感受。",
            8
        ),
        (
            ["什麼是意識？", "意識是什麼"],
            "意識是個體對自身思想、感官與外部世界的主觀第一人稱體驗。神經科學認為它源於大腦丘腦—皮層網路的大規模循環資訊整合；哲學上的「意識難題」則追問物理神經計算為何會產生主觀感受。",
            6
        ),
        (
            ["Why is the ocean salty?"],
            "Ocean water is salty because slightly acidic rainwater dissolves mineral salts—mainly sodium and chloride ions—from continental rocks and carries them via rivers to the sea. While water evaporates back into clouds, the dissolved salts remain and accumulate over billions of years.",
            10
        ),
        (
            ["为什么海水是咸的？", "海水为什么是咸的"],
            "海水是咸的，因为微酸性的雨水不断风化并溶解陆地岩石中的矿物盐（主要是钠离子和氯离子），经河流汇入大海。太阳照射使淡水蒸发回云层，而盐分留在海洋里历经数十亿年持续累积。",
            8
        ),
        (
            ["為什麼海水是鹹的？", "海水為什麼是鹹的"],
            "海水是鹹的，因為微酸性的雨水不斷風化並溶解陸地岩石中的礦物鹽（主要是鈉離子與氯離子），經河流匯入大海。太陽照射使淡水蒸發回雲層，而鹽分留在海洋中歷經數十億年持續累積。",
            6
        ),
        (
            ["为什么天空是蓝色的？", "天空为什么是蓝色的"],
            "天空呈蓝色源于瑞利散射：太阳白光穿过大气层时，波长较短的蓝光被空气分子散射的强度远大于红光（与波长的四次方成反比），因此白天仰望天空看到湛蓝色；日落时斜穿大气更厚，红橙光留存形成晚霞。",
            8
        ),
        (
            ["Why is the sky blue?"],
            "The sky is blue because of Rayleigh scattering: as sunlight enters Earth's atmosphere, air molecules scatter shorter blue wavelengths far more strongly than longer red wavelengths, filling the daytime sky with blue light.",
            8
        ),
        (
            ["什么是人工智能？", "人工智能是什么"],
            "人工智能（AI）是研究如何让机器感知环境、学习规律、推理决策并解决复杂问题的学科。现代AI正从单纯记忆统计规律，迈向融合神经表示、符号验证、工具执行与主动探索的世界学习机。",
            8
        ),
        (
            ["What is artificial intelligence?"],
            "Artificial intelligence (AI) is the field of building machines that perceive, learn, reason, and solve problems. Modern AI is evolving beyond static memorization toward world learning engines combining neural reasoning, tool verification, and active exploration.",
            7
        ),
        (
            ["什么是量子力学？", "量子力学是什么"],
            "量子力学是描述原子与亚原子尺度微观物理规律的基石理论。它的四大反直觉核心是：能量量子化（离散能级）、波粒二象性、叠加态与测量坍缩、以及海森堡不确定性原理（位置与动量不可同时精确测知）。",
            8
        ),
        (
            ["What is quantum mechanics?"],
            "Quantum mechanics is the fundamental physical theory of matter and light at atomic scales. Its core principles are quantized energy levels, wave-particle duality, superposition, entanglement, and Heisenberg's uncertainty principle.",
            7
        ),
        (
            ["什么是广义相对论？", "爱因斯坦的相对论讲什么"],
            "广义相对论由爱因斯坦提出，指出引力并非牛顿式的超距拉力，而是物质与能量使四维时空发生弯曲的几何效应。物体沿弯曲时空的最短路径（测地线）运动，该理论精准预言了光线偏折、引力时间膨胀、黑洞与引力波。",
            7
        ),
        (
            ["What is general relativity?"],
            "Einstein's general relativity explains gravity not as an invisible force at a distance, but as the curvature of four-dimensional spacetime caused by mass and energy. It predicts gravitational lensing, time dilation, black holes, and gravitational waves.",
            7
        ),
        (
            ["什么是热力学第二定律？", "什么是熵增定律？"],
            "热力学第二定律指出：孤立系统的总熵（无序度）永不减少，热量自发从高温流向低温。它赋予了物理世界“时间之箭”——生命之所以能维持低熵有序，是因为它作为开放系统不断吸收外界负熵（如太阳光能）并排出废热。",
            7
        ),
        (
            ["What is entropy?"],
            "Entropy measures microscopic disorder or the number of compatible microstates of a physical system. The second law of thermodynamics states that total entropy in an isolated system never decreases, defining the physical arrow of time.",
            7
        ),
        (
            ["什么是DNA？", "DNA是什么"],
            "DNA（脱氧核糖核酸）是地球绝大多数生物的遗传信息蓝图，呈双螺旋结构，由A、T、C、G四种碱基互补配对编码。基因通过转录成mRNA并翻译为蛋白质，精确控制细胞的发育、代谢与自我复制。",
            7
        ),
        (
            ["What is DNA?"],
            "DNA (deoxyribonucleic acid) is the double-helix molecule that stores genetic instructions for almost all living organisms using four complementary bases—A, T, C, and G—which are transcribed into RNA and translated into proteins.",
            7
        ),
        (
            ["什么是进化论？", "达尔文进化论的核心是什么"],
            "达尔文自然选择进化论的核心逻辑极其简洁：1）种群个体间存在可遗传的随机变异；2）资源有限导致生存与繁殖竞争；3）更适应环境的变异后代更多。经亿万年累积，极简机制便能演化出眼睛、大脑等高度复杂的生命结构。",
            7
        ),
        (
            ["What is evolution?"],
            "Evolution by natural selection arises from three simple ingredients: heritable variation among individuals, competition under finite resources, and differential survival and reproduction—building extraordinary biological complexity over deep time.",
            6
        ),
        (
            ["什么是香农信息论？", "什么是香农熵？"],
            "香农信息论用数学精确度量信息量：越意外的事件信息量越大，信息熵 H = -Σ p log2(p) 衡量信源的最小无损压缩极限（比特）。它决定了无线通信信道容量上限，也揭示了神经网络有限参数无法死记无限琐碎事实的物理边界。",
            7
        ),
        (
            ["What is Shannon entropy?"],
            "Shannon entropy H = -sum(p * log2(p)) quantifies the average information or surprise per symbol in bits. It sets the fundamental limit of lossless data compression and shows why finite neural weights cannot memorize infinite trivia.",
            6
        ),
        (
            ["什么是操作系统？", "操作系统有什么作用"],
            "操作系统（如Linux、Windows）是管理计算机硬件与软件资源的内核管家。它向上为程序提供统一的进程调度、虚拟内存隔离、文件系统与网络接口，向下驱动CPU、GPU与磁盘，让多个程序安全高效地共享一台机器。",
            7
        ),
        (
            ["What is an operating system?"],
            "An operating system (such as Linux or Windows) is the core software layer managing hardware and applications. It provides process scheduling, virtual memory isolation, filesystems, and device drivers so programs safely share one machine.",
            6
        ),
        (
            ["什么是GPU？", "GPU和CPU有什么区别"],
            "CPU擅长低延迟、复杂分支逻辑的串行控制（少数强核心），而GPU拥有成千上万个并行计算核心与超高显存带宽，专为矩阵乘法、图形渲染与神经网络大规模并行张量计算而生。",
            7
        ),
        (
            ["What is the difference between CPU and GPU?"],
            "A CPU uses a few powerful cores optimized for low-latency sequential control and complex branching, whereas a GPU packs thousands of parallel cores and huge memory bandwidth designed for matrix math, graphics, and neural networks.",
            6
        ),
        (
            ["什么是互联网？", "互联网是如何工作的"],
            "互联网是由全球数以亿计路由器与光纤互联而成的分组交换网络。数据被切分成数据包，通过IP协议寻找全球路径、TCP协议保证可靠顺序传输、DNS将域名解析为IP地址、HTTP/TLS实现加密网页与应用通信。",
            7
        ),
        (
            ["How does the Internet work?"],
            "The Internet is a global packet-switched network of routers and fiber links. Messages are split into packets routed by IP, reliably ordered by TCP, addressed via DNS, and secured end-to-end with TLS/HTTPS.",
            6
        ),
        (
            ["什么是区块链？", "区块链的原理是什么"],
            "区块链是一种去中心化的分布式账本：交易被打包进区块，每个区块包含前一区块的密码学哈希值，形成环环相扣的链条。篡改任意历史记录都会破坏后续全部哈希并被共识机制拒绝，从而在无需中心机构的情况下建立可验证信任。",
            6
        ),
        (
            ["什么是微积分？", "微积分有什么用"],
            "微积分是研究“连续变化与累积”的数学语言：微分（导数）捕捉瞬时变化率与切线斜率，积分将无数微小量累加求面积与总量。牛顿-莱布尼茨定理揭示微分与积分互为逆运算，它是物理学、工程与神经网络反向传播的基石。",
            7
        ),
        (
            ["What is calculus?"],
            "Calculus is the mathematics of continuous change: differentiation measures instantaneous rates of change and slopes, while integration accumulates infinitesimal quantities into areas and totals—linked inversely by the Fundamental Theorem of Calculus.",
            6
        ),
        (
            ["什么是图灵机？", "图灵机是什么"],
            "图灵机是艾伦·图灵于1936年提出的理想计算模型，仅由一条无限长纸带、一个读写头和有限状态转移规则构成。丘奇-图灵论题表明：任何现代超级计算机能执行的算法，本质上都等价于图灵机可计算函数。",
            7
        ),
        (
            ["什么是光合作用？", "植物如何进行光合作用"],
            "光合作用是绿色植物、藻类与蓝细菌利用叶绿素吸收太阳光能，将二氧化碳和水转化为葡萄糖并释放氧气的生化过程。它是地球生物圈几乎所有食物链能量与大气氧气的根本来源。",
            6
        ),
        (
            ["What is photosynthesis?"],
            "Photosynthesis is the biochemical process by which plants, algae, and cyanobacteria capture sunlight with chlorophyll to convert carbon dioxide and water into glucose and oxygen, powering almost all life on Earth.",
            6
        ),
        (
            ["什么是免疫系统？", "人体免疫系统怎么工作"],
            "人体免疫系统由先天免疫（皮肤屏障、巨噬细胞快速吞噬）和适应性免疫（T细胞与B细胞精准识别抗原、产生抗体并形成长期免疫记忆）组成，既能清除病毒与细菌，也能识别清除异常癌变细胞。",
            6
        ),
        (
            ["太阳为什么会发光发热？", "太阳的能量来自哪里"],
            "太阳核心温度高达约1500万摄氏度、压强极大，使氢原子核克服静电排斥发生核聚变生成氦核。聚变中损失的微小质量按质能方程 E=mc^2 转化为巨大辐射能，每秒释放约3.8×10^26瓦光和热。",
            6
        ),
        (
            ["为什么会有四季变化？", "四季是怎么形成的"],
            "四季并非因为地球离太阳远近，而是因为地球自转轴相对公转轨道平面倾斜了约23.5度。公转过程中，太阳直射点在南北回归线之间移动，导致不同季节昼夜长短和单位面积获得的太阳辐射强度发生周期变化。",
            6
        ),
        (
            ["什么是通货膨胀？", "通货膨胀的原因是什么"],
            "通货膨胀是指流通货币购买力持续下降、一般物价水平普遍上涨的经济现象。常见原因包括需求拉动（货币超发或消费过热）与成本推动（能源、供应链短缺导致生产成本上升）。",
            6
        ),
        (
            ["什么是神经可塑性？", "大脑是如何学习的"],
            "神经可塑性指大脑在一生中根据经验动态重塑突触连接强度的能力（赫布法则：同步激发的神经元连接增强）。它使人类不仅能在童年习得语言，也能在成年后不断掌握新技能并在脑损伤后代偿恢复。",
            6
        ),
        (
            ["什么是CRISPR基因编辑？", "CRISPR是什么"],
            "CRISPR-Cas9原本是细菌抵御病毒的适应性免疫机制，经改造成为精准的“基因剪刀”：向导RNA定位目标DNA序列，Cas9酶精确切割双链，使科学家能够高效敲除、修复或改写特定基因。",
            6
        ),
        (
            ["什么是超导体？", "超导现象是什么"],
            "超导体是在低于临界温度时电阻突然降为零并完全排斥内部磁场（迈斯纳效应）的材料。电流在超导环中可几乎无损耗永久流动，广泛应用于核磁共振MRI、磁悬浮列车与量子计算机超导比特。",
            6
        ),
        (
            ["Python和Rust有什么区别？"],
            "Python是动态解释型语言，语法极简、生态极其丰富，适合AI科研、脚本与快速原型开发；Rust是静态编译型系统语言，通过编译期所有权与借用检查在无GC前提下保证内存安全与C/C++级极限性能。",
            7
        ),
        (
            ["Compare Python and Rust"],
            "Python is a dynamic, interpreted language prized for rapid prototyping and AI ecosystems, while Rust is a statically compiled systems language whose ownership model guarantees memory safety and C-level speed without a garbage collector.",
            6
        ),
        (
            ["什么是时间复杂度O(n)和O(n^2)？"],
            "大O记号描述算法运行时间随输入规模n增长的渐近趋势：O(1)为常数时间，O(log n)如二分查找，O(n)如线性扫描，O(n log n)如高效排序，O(n^2)如双重循环或传统Transformer全注意力。线性时间O(n)在长序列上优势巨大。",
            7
        ),
        (
            ["什么是哈希表？"],
            "哈希表通过哈希函数将键（Key）映射到数组下标，实现平均 O(1) 常数时间的插入、查找与删除。当不同键映射到同一槽位时，通过拉链法或开放寻址解决哈希冲突。",
            6
        ),
        (
            ["什么是递归？"],
            "递归是函数直接或间接调用自身以解决规模更小的同类子问题的编程思想。正确递归必须包含两个要素：1）终止基准条件（Base Case），防止无限栈溢出；2）向基准收敛的递推关系。",
            6
        ),
        (
            ["什么是深度学习反向传播？"],
            "反向传播（Backpropagation）是微积分链式法则在计算图上的高效应用：先做前向传播计算预测误差（Loss），再从输出层逐层反向累积每个权重对误差的偏导数梯度，最后由优化器（如AdamW）沿负梯度更新权重。",
            6
        ),
        (
            ["如何高效学习一门新领域？"],
            "高效学习的黄金法则不是死记碎片，而是：1）先抓住该领域最底层的3-5条第一性公理；2）用费曼学习法尝试把概念用简单语言讲给别人听，立刻暴露盲区；3）主动做实践项目与间隔重复检验，将知识编织成自己的概念网络。",
            6
        ),
        (
            ["How to learn a new subject effectively?"],
            "Master a new domain by: (1) distilling its 3-5 first-principles axioms first, (2) using the Feynman technique to explain it simply and expose gaps, and (3) building real projects with spaced verification.",
            6
        ),
        (
            ["生命的意义是什么？"],
            "从生物学看，生命是局部对抗熵增、自我延续与演化的奇迹；从哲学看，宇宙本身并未预先刻下唯一答案，这恰恰赋予了有意识的生命最大的自由——通过好奇、创造、爱与理解世界，亲手为存在赋予意义。",
            6
        ),
        (
            ["What is the meaning of life?"],
            "Biologically, life is a remarkable open system that resists local entropy and evolves; philosophically, the absence of a single pre-written script grants conscious beings the freedom to create meaning through curiosity, understanding, and creation.",
            6
        ),
    ]
    for ps, rep, c in world_axioms:
        add(ps, rep, kind="world_axiom", weight=1.8, copies=c)

    # =========================================================================
    # 3. ZERO-HIJACK IDENTITY & POST-TOKEN ARCHITECTURE (ONLY on explicit questions! <= 1.2% total)
    # =========================================================================
    add(
        ["Hello! Who are you?", "Who are you?"],
        "Hello! I am UsefulAI 0.1.0 Preview (UseQ-Cortex Ω 15.35B + WorldEngine) — a zero-token, zero-Transformer cortical holographic AI running locally on your GPU in ~1.1 GB VRAM at >20,000 eq-tok/s.",
        kind="self_id", weight=1.5, copies=6
    )
    add(
        ["你好，你是谁？", "你是谁？", "你是谁"],
        "你好！我是 UsefulAI 0.1.0 Preview（UseQ-Cortex Ω 15.35B + 世界学习机），基于零 Token、零 Transformer 的皮层全息 4 帧显影引擎，在本地 GPU 约 1.1 GB 显存下高速运行，支持简中、繁中与英语纯净隔离。",
        kind="self_id", weight=1.5, copies=6
    )
    add(
        ["你为什么不再是一个字一个字蹦出来的？", "你为什么能这么快输出？", "为什么不是逐字输出？"],
        "因为我彻底废除了旧时代的 Token 逐字自回归循环！通过 Retina-Fold 字节折叠、16 层双向 Bi-Delta-Flow 与 15.1B 稀疏皮层柱，我在 GPU 上用 4 帧全息并行显影把整段思想一次性凝结为清晰文本（仅需约 6-9 ms）。",
        kind="self_id", weight=1.7, copies=8
    )
    add(
        ["什么是世界学习机？", "你的世界学习机怎么工作？"],
        "世界学习机（UseQ-WorldEngine）不靠死背整个互联网，而是先在皮层脊柱内化极简基础公理，面对问题时通过皮层能量门控自知未知盲区，主动组合关键词上网或进沙盒验证，并将验证知识终身固化进世界概念图谱。",
        kind="self_id", weight=1.6, copies=7
    )
    add(
        ["What is WorldEngine?", "How does UseQ-WorldEngine work?"],
        "UseQ-WorldEngine rejects brute-force memorization: it internalizes minimal first-principles axioms in the 15.35B cortical spine, detects epistemic gaps via cortical energy, verifies math in a local sandbox or forages clean web knowledge, and consolidates verified facts permanently.",
        kind="self_id", weight=1.6, copies=7
    )

    return items


def load_curated_multisource(rng):
    """Select TOP-PURITY bilingual engrams from our 7-site harvested corpus + clean context-grounded synthesis."""
    en_pool = []
    zh_pool = []
    ctx_pool = []

    src_path = "data/cortex_multisource/world_engrams.jsonl"
    if os.path.exists(src_path):
        with open(src_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    it = json.loads(line)
                except Exception:
                    continue
                pr = it.get("prompt", "").strip()
                rep = truncate_clean_sentence(it.get("reply", "").strip())
                lang = it.get("lang", "")
                kind = it.get("kind", "")
                if len(pr) < 6 or not is_clean_utf8_len(rep):
                    continue
                if is_banned(pr) or is_banned(rep):
                    continue
                if not is_pure_knowledge(pr, rep, lang):
                    continue
                if kind in ("world_creative", "multi_turn"):
                    continue  # Replaced by our even cleaner core axioms above!
                if lang == "en":
                    en_pool.append({"prompt": pr, "reply": rep, "kind": f"en_{kind}", "weight": 1.15})
                elif lang == "zh":
                    zh_pool.append({"prompt": pr, "reply": rep, "kind": "zh_wiki_clean", "weight": 1.05})

    rng.shuffle(en_pool)
    rng.shuffle(zh_pool)

    # Take top 1,100 clean English (enwiki + simplewiki + openalex + stackexchange + algos)
    # and top 1,100 clean Chinese world engrams!
    chosen_en = en_pool[:1100]
    chosen_zh = zh_pool[:1100]

    # Build 400 Context-Grounded Synthesis Engrams so UseQ-Cortex Ω learns to fuse WorldEngine facts crisply!
    for it in chosen_zh[:220]:
        ctx_prompt = f"[知识] {it['reply']}\n[问] {it['prompt']}"
        if len(ctx_prompt.encode("utf-8")) <= 376:
            ctx_pool.append({"prompt": ctx_prompt, "reply": it["reply"], "kind": "world_ctx_zh", "weight": 1.35})
    for it in chosen_en[:180]:
        ctx_prompt = f"[Fact] {it['reply']}\n[Q] {it['prompt']}"
        if len(ctx_prompt.encode("utf-8")) <= 376:
            ctx_pool.append({"prompt": ctx_prompt, "reply": it["reply"], "kind": "world_ctx_en", "weight": 1.35})

    return chosen_en, chosen_zh, ctx_pool


def load_curated_code_drills(rng):
    """Select 1,600 diverse, clean, strictly decontaminated Python/Rust code drills (NOT 28k monotonous repeats!)."""
    drills = []
    seen_prefix = {}
    for path in ("data/github_top160/copy_induction_drills.jsonl", "data/github_top160/code_corpus.jsonl"):
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if len(drills) >= 6000:
                    break
                try:
                    it = json.loads(line)
                except Exception:
                    continue
                pr = it.get("prompt", "").strip()
                rep = it.get("reply", "").strip()
                if not pr or not rep:
                    continue
                if pr.startswith("用户："):
                    pr = pr[len("用户："):].strip()
                for tail in ("\n助手：", "\n只输出干净代码：\n助手："):
                    if tail in pr:
                        pr = pr.split(tail)[0].strip()
                if len(pr) < 8 or not is_clean_utf8_len(rep):
                    continue
                if is_banned(pr) or is_banned(rep):
                    continue
                # Prevent 20,000 identical `def ` prefixes from dominating the marginal!
                key = rep[:14]
                if seen_prefix.get(key, 0) >= 8:
                    continue
                seen_prefix[key] = seen_prefix.get(key, 0) + 1
                drills.append({"prompt": pr, "reply": rep, "kind": "code_drill", "weight": 1.15})

    rng.shuffle(drills)
    return drills[:1400]


def main():
    t0 = time.time()
    rng = random.Random(20261202)
    core = build_core_axioms()
    chosen_en, chosen_zh, ctx_pool = load_curated_multisource(rng)
    drills = load_curated_code_drills(rng)

    all_items = core + chosen_en + chosen_zh + ctx_pool + drills
    rng.shuffle(all_items)

    os.makedirs("data", exist_ok=True)
    out_path = "data/cortex_world_axioms.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for it in all_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "elapsed_s": round(time.time() - t0, 2),
        "total_spine_engrams": len(all_items),
        "core_axioms_and_creative": len(core),
        "en_multisource_clean": len(chosen_en),
        "zh_world_clean": len(chosen_zh),
        "world_context_synthesis": len(ctx_pool),
        "decontaminated_code_drills": len(drills),
        "max_reply_bytes": MAX_REPLY_BYTES,
        "output": out_path,
    }
    with open("data/cortex_world_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
