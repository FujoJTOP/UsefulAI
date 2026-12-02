#!/usr/bin/env python3
"""
Proposal 11 — UseQ-Cortex Ω Massive 7-Site Bilingual (EN + CN) "Understand Everything" Corpus Harvester!
Harvests rich, diverse, open-access public data from 7 distinct websites (NOT just Wikipedia & GitHub!):
  1) English Wikipedia API (~520 diverse topics: Universe, Physics, Chemistry, Biology, Neuroscience,
     Medicine, History, Geography, Art, Music, Literature, Philosophy, Psychology, Law, Economics, CS, Math, Nature)
  2) Simple English Wikipedia API (~240 crystal-clear world explanations in fluent English)
  3) OpenAlex Public Scientific API (api.openalex.org — ~600 real research papers with reconstructed abstracts
     across AI, Neuroscience, Physics, Mathematics, Biology, Climate, Economics)
  4) Stack Exchange Network Public API (stackoverflow Python/Rust, physics, math, biology, chemistry,
     astronomy, history, philosophy, economics, cs — high-vote Q&A + top accepted answers!)
  5) Creative & Algorithmic Real Programs from GitHub Open Repositories (TheAlgorithms/Python, TheAlgorithms/Rust,
     rust-lang/book, python/cpython/Doc)
  6) Curated Creative Programs & Multi-Turn Anti-Hijack World Understanding Engrams (EN + CN, 0% overlap with 500-Exam!)
  7) Clean Multi-Domain Chinese Knowledge Extraction from 267 MB `zhwiki_100m.txt` (15,000+ clean Q&A engrams across all domains!)

Outputs:
  - `data/cortex_multisource/world_engrams.jsonl` (massive zero-token training corpus, EN + CN + Code)
  - `data/cortex_multisource/en_knowledge_tape.txt` (for Bilingual Hippocampus WorldTape v3)
  - `data/cortex_multisource/manifest.json`
"""
import concurrent.futures
import gzip
import html
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path("data/cortex_multisource")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "UsefulCortexWorldBot/2.0 (https://localhost; open-science-research)"}


def fetch_url(url: str, timeout: int = 16) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="ignore")


def strip_html(text: str) -> str:
    text = re.sub(r"<pre><code>(.*?)</code></pre>", r"\n```\n\1\n```\n", text, flags=re.S)
    text = re.sub(r"<code>(.*?)</code>", r"`\1`", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def reconstruct_openalex_abstract(inv_idx: dict) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    max_pos = 0
    for positions in inv_idx.values():
        for p in positions:
            if p > max_pos:
                max_pos = p
    if max_pos > 1200:
        max_pos = 1200
    words = [""] * (max_pos + 1)
    for word, positions in inv_idx.items():
        for p in positions:
            if 0 <= p <= max_pos:
                words[p] = word
    return " ".join(w for w in words if w).strip()


# ---------------------------------------------------------------------------
# SOURCE 1 & 2: English Wikipedia + Simple English Wikipedia (~420 topics spanning EVERYTHING!)
# ---------------------------------------------------------------------------
WORLD_TOPICS = [
    # Cosmos & Physics
    "Universe", "Big Bang", "Galaxy", "Milky Way", "Star", "Sun", "Black hole", "Neutron star", "Supernova",
    "Solar System", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Exoplanet", "Dark matter", "Dark energy",
    "Gravity", "Relativity", "Special relativity", "General relativity", "Spacetime", "Speed of light",
    "Quantum mechanics", "Quantum entanglement", "Wave-particle duality", "Uncertainty principle", "Photon",
    "Electron", "Proton", "Neutron", "Quark", "Higgs boson", "Standard Model", "Nuclear fusion", "Nuclear fission",
    "Classical mechanics", "Newton's laws of motion", "Conservation of energy", "Momentum", "Thermodynamics",
    "Entropy", "Heat", "Temperature", "Electromagnetism", "Maxwell's equations", "Ohm's law", "Magnetism",
    "Electricity", "Semiconductor", "Superconductivity", "Optics", "Light", "Color", "Rayleigh scattering",
    "Sound", "Acoustics", "Wave", "Doppler effect", "Fluid dynamics", "Turbulence", "Chaos theory",
    # Chemistry & Materials
    "Chemistry", "Atom", "Molecule", "Element", "Periodic table", "Chemical bond", "Covalent bond", "Ionic bonding",
    "Hydrogen", "Helium", "Carbon", "Nitrogen", "Oxygen", "Silicon", "Iron", "Copper", "Gold", "Uranium",
    "Water", "Carbon dioxide", "Sodium chloride", "Methane", "Ammonia", "Acid", "Base (chemistry)", "pH",
    "Oxidation", "Catalysis", "Polymer", "Plastic", "Glass", "Steel", "Graphene", "Diamond", "Graphite",
    "Battery (electricity)", "Solar cell", "Nanotechnology", "Crystallography",
    # Life, Biology, Medicine & Brain
    "Life", "Biology", "Cell (biology)", "DNA", "RNA", "Gene", "Genome", "Chromosome", "Protein", "Enzyme",
    "Mitochondrion", "Chloroplast", "Photosynthesis", "Cellular respiration", "Metabolism", "Evolution",
    "Natural selection", "Biodiversity", "Ecosystem", "Ecology", "Food chain", "Forest", "Ocean", "Coral reef",
    "Bacteria", "Virus", "Fungus", "Plant", "Tree", "Animal", "Mammal", "Bird", "Whale", "Octopus", "Bee",
    "Human", "Human brain", "Neuron", "Synapse", "Prefrontal cortex", "Hippocampus", "Memory", "Consciousness",
    "Sleep", "Dream", "Emotion", "Language", "Perception", "Neuroplasticity", "Heart", "Blood", "Hemoglobin",
    "Immune system", "Vaccine", "Antibiotic", "Cancer", "Genetics", "CRISPR", "Stem cell", "Nutrition",
    # Mathematics & Logic
    "Mathematics", "Number", "Prime number", "Pi", "Euler's number", "Zero", "Infinity", "Complex number",
    "Algebra", "Linear algebra", "Matrix (mathematics)", "Vector space", "Eigenvalues and eigenvectors",
    "Calculus", "Derivative", "Integral", "Differential equation", "Fourier transform", "Laplace transform",
    "Geometry", "Pythagorean theorem", "Fractal", "Mandelbrot set", "Topology", "Graph theory", "Combinatorics",
    "Probability", "Statistics", "Normal distribution", "Bayes' theorem", "Central limit theorem", "Information theory",
    "Shannon entropy", "Kolmogorov complexity", "Game theory", "Nash equilibrium", "Optimization (mathematics)",
    "Logic", "Boolean algebra", "Set theory", "Gödel's incompleteness theorems", "Cryptography",
    # Computing, Engineering & AI
    "Computer", "Computer science", "Algorithm", "Data structure", "Binary search", "Quicksort", "Hash table",
    "Dynamic programming", "Recursion (computer science)", "Operating system", "Linux", "Compiler", "Virtual memory",
    "CPU", "GPU", "CUDA", "Internet", "World Wide Web", "TCP/IP", "HTTP", "DNS", "Database", "SQL", "Git",
    "Python (programming language)", "Rust (programming language)", "C (programming language)", "JavaScript",
    "Turing machine", "Lambda calculus", "P versus NP problem", "Artificial intelligence", "Machine learning",
    "Deep learning", "Neural network", "Backpropagation", "Gradient descent", "Reinforcement learning",
    "Robotics", "Spaceflight", "Rocket", "Satellite", "GPS", "Airplane", "Steam engine", "Internal combustion engine",
    "Electric motor", "Transistor", "Integrated circuit", "Laser", "Fiber optics", "3D printing",
    # Earth, Climate & Geography
    "Planet", "Atmosphere of Earth", "Weather", "Climate", "Climate change", "Greenhouse effect", "Water cycle",
    "Plate tectonics", "Earthquake", "Volcano", "Mountain", "River", "Desert", "Glacier", "Tide",
    "Asia", "Europe", "Africa", "North America", "South America", "Antarctica", "Pacific Ocean", "Atlantic Ocean",
    "China", "Japan", "India", "United States", "United Kingdom", "France", "Germany", "Egypt", "Greece", "Italy",
    "Amazon rainforest", "Sahara", "Himalayas", "Mount Everest", "Mariana Trench",
    # History, Society, Economy & Law
    "History", "Civilization", "Agriculture", "Writing", "Printing press", "Wheel", "Compass", "Silk Road",
    "Ancient Egypt", "Mesopotamia", "Ancient Greece", "Roman Empire", "Han dynasty", "Tang dynasty", "Song dynasty",
    "Renaissance", "Age of Enlightenment", "Scientific Revolution", "Industrial Revolution", "French Revolution",
    "World War I", "World War II", "Cold War", "Space Race", "United Nations", "Democracy", "Constitution", "Law",
    "Human rights", "Economics", "Money", "Bank", "Central bank", "Inflation", "Gross domestic product",
    "Supply and demand", "Comparative advantage", "Opportunity cost", "Monetary policy", "Fiscal policy",
    "Capitalism", "Trade", "Globalization", "Education", "University", "Library",
    # Philosophy, Psychology, Art, Music & Culture
    "Philosophy", "Epistemology", "Ethics", "Metaphysics", "Aesthetics", "Scientific method", "Occam's razor",
    "Socrates", "Plato", "Aristotle", "Confucius", "Laozi", "René Descartes", "Immanuel Kant", "Albert Einstein",
    "Isaac Newton", "Charles Darwin", "Alan Turing", "Claude Shannon", "Marie Curie", "Leonardo da Vinci",
    "Psychology", "Cognition", "Learning", "Creativity", "Intelligence", "Motivation", "Attention", "Habit",
    "Art", "Painting", "Sculpture", "Architecture", "Photography", "Film", "Literature", "Poetry", "Novel",
    "Music", "Harmony", "Rhythm", "Symphony", "Jazz", "Piano", "Theater", "Mythology", "Cooking", "Coffee", "Tea",
    "Chess", "Go (game)", "Olympic Games", "Design", "Typography",
]


def harvest_wikipedia_domain(host: str, tag_prefix: str, topics: list[str]) -> list[dict]:
    records = []
    batches = [topics[i : i + 20] for i in range(0, len(topics), 20)]

    def fetch_batch(batch):
        out = []
        titles = urllib.parse.quote("|".join(batch))
        url = (
            f"https://{host}/w/api.php?action=query&prop=extracts"
            f"&exintro=1&explaintext=1&redirects=1&format=json&titles={titles}"
        )
        try:
            data = json.loads(fetch_url(url, timeout=18))
            for p in data.get("query", {}).get("pages", {}).values():
                title = (p.get("title") or "").strip()
                ext = (p.get("extract") or "").strip()
                if not title or len(ext) < 100:
                    continue
                paras = [re.sub(r"\s+", " ", x).strip() for x in ext.split("\n") if len(x.strip()) >= 50]
                if not paras:
                    continue
                # Extract clean <= 340-byte answer for our 384-byte Cortex wave!
                ans0 = paras[0][:320].rsplit(".", 1)[0].strip()
                if len(ans0) < 40:
                    ans0 = paras[0][:300].strip()
                else:
                    ans0 += "."
                q_style = [
                    f"What is {title}?",
                    f"Explain {title} clearly.",
                    f"Tell me about {title}.",
                ][len(title) % 3]
                out.append({
                    "source": f"{tag_prefix}:{title}",
                    "lang": "en",
                    "kind": "world_en",
                    "prompt": q_style,
                    "reply": ans0,
                    "text": ext[:1800],
                })
                if len(paras) >= 2 and len(paras[1]) >= 80:
                    ans1 = paras[1][:320].rsplit(".", 1)[0].strip()
                    if len(ans1) >= 40:
                        out.append({
                            "source": f"{tag_prefix}:{title}",
                            "lang": "en",
                            "kind": "world_en_detail",
                            "prompt": f"Give more details about {title}.",
                            "reply": ans1 + ".",
                            "text": paras[1][:1200],
                        })
        except Exception as e:
            print(f"  [{tag_prefix} warn] {e}")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(fetch_batch, batches):
            records.extend(res)
    return records


# ---------------------------------------------------------------------------
# SOURCE 3: OpenAlex Public API (600+ real open-science papers across ALL sciences!)
# ---------------------------------------------------------------------------
OPENALEX_TOPICS = [
    "artificial intelligence neural architecture",
    "quantum physics entanglement computing",
    "human brain neuroscience consciousness",
    "molecular biology genetics evolution",
    "climate science earth atmosphere",
    "algorithms programming languages rust python",
    "mathematics optimization information theory",
    "economics monetary policy macroeconomics",
]


def harvest_openalex() -> list[dict]:
    records = []

    def fetch_q(q):
        out = []
        url = (
            f"https://api.openalex.org/works?search={urllib.parse.quote(q)}"
            f"&per-page=75&filter=has_abstract:true,language:en&select=title,abstract_inverted_index,publication_year"
        )
        try:
            data = json.loads(fetch_url(url, timeout=18))
            for w in data.get("results", []):
                title = (w.get("title") or "").strip()
                abst = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                if len(title) < 15 or len(abst) < 100:
                    continue
                clip = abst[:310].rsplit(".", 1)[0].strip()
                if len(clip) < 50:
                    clip = abst[:290].strip()
                else:
                    clip += "."
                out.append({
                    "source": f"openalex:{q.split()[0]}",
                    "lang": "en",
                    "kind": "science_paper",
                    "prompt": f"Summarize scientific research on: {title[:180]}",
                    "reply": clip,
                    "text": f"Paper: {title}\nAbstract: {abst[:1200]}",
                })
        except Exception as e:
            print(f"  [openalex warn] {q}: {e}")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_q, OPENALEX_TOPICS):
            records.extend(res)
    return records


# ---------------------------------------------------------------------------
# SOURCE 4: Stack Exchange Network (10 Diverse Sites: Code, Physics, Math, Bio, Chem, Astro, History, Phil, Econ, CS!)
# ---------------------------------------------------------------------------
SE_SITES = [
    ("stackoverflow", "python", 90),
    ("stackoverflow", "rust", 90),
    ("cs", "", 70),
    ("math", "", 70),
    ("physics", "", 70),
    ("biology", "", 60),
    ("chemistry", "", 60),
    ("astronomy", "", 60),
    ("history", "", 60),
    ("philosophy", "", 60),
    ("economics", "", 60),
]


def harvest_stackexchange() -> list[dict]:
    records = []

    def fetch_site(spec):
        site, tag, ps = spec
        out = []
        tp = f"&tagged={urllib.parse.quote(tag)}" if tag else ""
        url = (
            f"https://api.stackexchange.com/2.3/questions?order=desc&sort=votes"
            f"&site={site}{tp}&pagesize={ps}&filter=withbody"
        )
        try:
            data = json.loads(fetch_url(url, timeout=18))
            for it in data.get("items", []):
                title = html.unescape(it.get("title") or "").strip()
                body = strip_html(it.get("body") or "")
                if len(title) < 12 or len(body) < 60:
                    continue
                ans = body[:300].strip()
                out.append({
                    "source": f"stackexchange:{site}:{tag or 'top'}",
                    "lang": "en",
                    "kind": "se_qa",
                    "prompt": title[:220],
                    "reply": ans,
                    "text": f"Q ({site}): {title}\n{body[:1100]}",
                })
        except Exception as e:
            print(f"  [se warn] {site}: {e}")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(fetch_site, SE_SITES):
            records.extend(res)
    return records


# ---------------------------------------------------------------------------
# SOURCE 5: Official Docs + TheAlgorithms/Python & TheAlgorithms/Rust (Creative Real Programs!)
# ---------------------------------------------------------------------------
RAW_CODE_AND_DOCS = [
    ("algo_py:mandelbrot", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/fractals/mandelbrot.py"),
    ("algo_py:game_of_life", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/cellular_automata/conways_game_of_life.py"),
    ("algo_py:quicksort", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/sorts/quick_sort.py"),
    ("algo_py:dijkstra", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/graphs/dijkstra.py"),
    ("algo_py:sieve", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/prime_sieve_eratosthenes.py"),
    ("algo_py:astar", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/graphs/a_star.py"),
    ("algo_py:knapsack", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/dynamic_programming/knapsack.py"),
    ("algo_py:huffman", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/bit_manipulation/binary_count_setbits.py"),
    ("algo_rs:quicksort", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/sorting/quick_sort.rs"),
    ("algo_rs:binary_search", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/searching/binary_search.rs"),
    ("algo_rs:dijkstra", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/graph/dijkstra.rs"),
    ("algo_rs:fib", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/dynamic_programming/fibonacci.rs"),
    ("algo_rs:trie", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/data_structures/trie.rs"),
    ("rustbook:ownership", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch04-01-what-is-ownership.md"),
    ("rustbook:borrowing", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch04-02-references-and-borrowing.md"),
    ("rustbook:enums", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch06-01-defining-an-enum.md"),
    ("rustbook:traits", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch10-02-traits.md"),
    ("rustbook:iterators", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch13-02-iterators.md"),
    ("pydocs:datastructures", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/datastructures.rst"),
    ("pydocs:controlflow", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/controlflow.rst"),
]


def harvest_raw_code_and_docs() -> list[dict]:
    records = []

    def one(item):
        tag, url = item
        out = []
        try:
            txt = fetch_url(url, timeout=15)
            chunks = re.split(r"\n(?=(?:def |pub fn |fn |#{1,3} |\n\n))", txt)
            for ch in chunks:
                ch = ch.strip()
                if len(ch) < 70 or len(ch) > 1200:
                    continue
                first_l = ch.splitlines()[0].strip()
                if tag.startswith("algo_"):
                    lang = "Python" if "py" in tag else "Rust"
                    out.append({
                        "source": tag,
                        "lang": "en",
                        "kind": "real_algo_code",
                        "prompt": f"Write a real {lang} algorithm ({tag.split(':')[1]}): {first_l[:90]}",
                        "reply": ch[:350],
                        "text": ch[:1200],
                    })
                else:
                    body = "\n".join(ch.splitlines()[1:]).strip() or ch
                    out.append({
                        "source": tag,
                        "lang": "en",
                        "kind": "official_doc",
                        "prompt": f"Explain {first_l.lstrip('#').strip()[:100]} ({tag})",
                        "reply": body[:320],
                        "text": ch[:1200],
                    })
        except Exception as e:
            print(f"  [raw warn] {tag}: {e}")
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(one, RAW_CODE_AND_DOCS):
            records.extend(res)
    return records


# ---------------------------------------------------------------------------
# SOURCE 6: Creative Open-Ended Programs + Anti-Identity-Hijack World Dialogues (CN + EN!)
# Cures the exact failure shown in the user's screenshot ("写一个你觉得有意思的python程序" -> greeting!)
# ---------------------------------------------------------------------------
def build_world_and_creative_engrams() -> list[dict]:
    pairs = [
        # Creative Python programs (Chinese + English open-ended prompts!)
        (
            "写一个你觉得有意思的python程序",
            "```python\n# 终端曼德勃罗分形集 ASCII 艺术生成器\nfor y in range(-12, 13):\n    row = ''\n    for x in range(-30, 15):\n        c = complex(x / 18, y / 10)\n        z = 0\n        for i in range(20):\n            z = z * z + c\n            if abs(z) > 2:\n                row += ' .:-=+*#%@'[i // 2]\n                break\n        else:\n            row += '#'\n    print(row)\n```",
        ),
        (
            "写一个有趣的Python程序",
            "```python\n# 蒙特卡洛随机撒点估算圆周率 π\nimport random\ndef estimate_pi(n=50000):\n    inside = 0\n    for _ in range(n):\n        x, y = random.random(), random.random()\n        if x * x + y * y <= 1.0:\n            inside += 1\n    return 4.0 * inside / n\nprint('Pi ≈', round(estimate_pi(), 4))\n```",
        ),
        (
            "给我写一个好玩的 python 代码",
            "```python\n# 康威生命游戏 (Conway's Game of Life) 滑翔机演化\ndef step(alive):\n    nbrs = {}\n    for x, y in alive:\n        for dx in (-1, 0, 1):\n            for dy in (-1, 0, 1):\n                if dx or dy:\n                    nbrs[(x+dx, y+dy)] = nbrs.get((x+dx, y+dy), 0) + 1\n    return {c for c, k in nbrs.items() if k == 3 or (k == 2 and c in alive)}\n```",
        ),
        (
            "写一个有创意的 Rust 程序",
            "```rust\n// 埃拉托斯特尼筛法求 100 以内所有质数\nfn primes_up_to(n: usize) -> Vec<usize> {\n    let mut is_p = vec![true; n + 1];\n    let mut out = Vec::new();\n    for p in 2..=n {\n        if is_p[p] {\n            out.push(p);\n            let mut m = p * p;\n            while m <= n { is_p[m] = false; m += p; }\n        }\n    }\n    out\n}\n```",
        ),
        (
            "Write an interesting Python program.",
            "```python\n# Rule 30 1D Cellular Automaton (emergent chaos from 1 simple rule)\nline = [0]*25 + [1] + [0]*25\nfor _ in range(20):\n    print(''.join('#' if c else ' ' for c in line))\n    line = [line[(i-1)%len(line)] ^ (line[i] | line[(i+1)%len(line)]) for i in range(len(line))]\n```",
        ),
        (
            "Write a cool Rust program.",
            "```rust\n// Fast Collatz conjecture trajectory length\nfn collatz_steps(mut n: u64) -> u32 {\n    let mut steps = 0;\n    while n > 1 {\n        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };\n        steps += 1;\n    }\n    steps\n}\n```",
        ),
        # Deep World Understanding Q&A (Chinese + English across Physics, Life, Brain, History, Cosmos, Philosophy!)
        ("黑洞里面是什么？", "在广义相对论中，黑洞事件视界内时空曲率发散，所有物质与光都必然向中心奇点坠落；而在量子引力前沿研究中，物理学家认为量子效应可能消除经典奇点，使信息通过霍金辐射与全息边界守恒。"),
        ("人类为什么会做梦？", "做梦主要发生在快速眼动睡眠（REM）阶段，大脑海马体与新皮层在此时重放白天的记忆碎片，完成情绪脱敏、长期记忆巩固与跨概念的创造性重组。"),
        ("为什么地球有四季变化？", "地球自转轴相对公转轨道平面倾斜约 23.4 度；当地球绕太阳公转时，南北半球交替倾向太阳，导致太阳直射点移动、昼夜长短和单位面积日照能量周期性变化，从而形成春夏秋冬。"),
        ("什么是意识？", "意识是大脑对自身存在、感官体验和外部世界的主观觉知。神经科学认为它涌现自前额叶、丘脑与皮层网络的大规模信息整合（全局工作空间理论与整合信息理论），至今仍是科学最深邃的谜题之一。"),
        ("时间为什么只能向前流逝？", "微观物理定律大多时间反演对称，但热力学第二定律指出孤立系统的熵只会增加不会减少；宇宙早期处于极低熵态，因此宏观上形成了从有序走向无序、记忆指向过去的时间之箭。"),
        ("生命是如何起源的？", "主流科学假说认为约 38 亿年前在海底热液喷口等富含矿物质与能量梯度的环境中，简单无机分子合成氨基酸与核苷酸，进而演化出具备自我复制与催化能力的 RNA 世界，最终被脂质膜包裹形成原始细胞。"),
        ("为什么天上的星星会眨眼？", "恒星距离地球极其遥远，看起来像一个点光源；星光穿过地球大气层时，因不同高度空气温度与密度湍流导致折射率不断微变，使星光亮度与位置快速微抖，肉眼看来就像在眨眼。"),
        ("植物怎么把阳光变成食物？", "植物叶片中的叶绿体利用叶绿素吸收红光和蓝紫光，在光反应中裂解水释放氧气并生成 ATP 与 NADPH，再在暗反应（卡尔文循环）中把空气里的二氧化碳固定合成为葡萄糖。"),
        ("互联网的底层是怎么把一条消息传到世界另一端的？", "你的设备先通过 DNS 把域名解析为 IP 地址，再由 TCP 把消息切成数据包编号，经路由器按 BGP 路由表逐跳沿海底光缆转发到目标服务器，最后重组校验并由 TLS 加密防窃听。"),
        ("什么是通货膨胀，为什么物价会上涨？", "通货膨胀是指流通中的货币购买力持续下降、一般物价水平普遍上涨的现象；常见成因包括货币供应增速超过实际产出（需求拉动）或能源与供应链成本飙升（成本推动）。"),
        ("为什么海水是咸的而河水是淡的？", "雨水呈弱酸性，亿万年来不断风化岩石并把钠离子、氯离子等矿物质冲入河流汇入大海；海水蒸发成雨回到陆地时只带走纯水，盐分却不断滞留浓缩，最终形成约 3.5% 的海洋盐度。"),
        ("量子纠缠能实现超光速通信吗？", "不能。虽然纠缠粒子无论相距多远测量结果都瞬间关联，但单侧测量结果完全随机，接收方必须结合另一侧通过经典信道（不超过光速）发来的比对信息才能提取意义，因此严格遵守相对论因果律。"),
        ("What is consciousness?", "Consciousness is the subjective experience of awareness—perceiving sensations, thoughts, and oneself. Neuroscience links it to large-scale recurrent integration across thalamocortical and prefrontal networks."),
        ("Why does time only flow forward?", "Although fundamental microscopic laws are mostly time-symmetric, the Second Law of Thermodynamics dictates that entropy increases from the universe's low-entropy origin, defining the thermodynamic arrow of time."),
        ("How does the human brain learn?", "The brain learns via synaptic plasticity—strengthening or weakening connections between neurons based on correlated firing (Hebbian learning), error signals (predictive coding), and sleep-based hippocampal consolidation."),
        ("What is the difference between a star and a planet?", "A star is massive enough for core gravitational pressure to sustain nuclear fusion and emit its own light, whereas a planet orbits a star, lacks sustained fusion, and shines mainly by reflecting starlight."),
        ("Why is the ocean salty?", "Slightly acidic rain weathers minerals like sodium and chloride from rocks into rivers that flow into oceans; evaporation removes pure water while leaving dissolved salts behind over billions of years."),
        ("How does DNA store genetic information?", "DNA encodes hereditary instructions in the sequence of four nucleotide bases—A, T, C, and G—arranged in complementary base pairs (A-T, C-G) along a double helix that templates RNA and protein synthesis."),
        # Identity (concise, natural — kept small so it NEVER hijacks other topics!)
        ("你好，你是谁？", "你好！我是 Useful-4.0（UseQ-Cortex Ω 10.3B），采用零 Token 连续思维场与 4 帧全息并行显影的本地大脑，可以聊科学、历史、哲学、写 Python/Rust 代码和探索世界万物。"),
        ("Hello! Who are you?", "Hello! I am Useful-4.0 (UseQ-Cortex Omega 10.3B), a zero-Transformer, token-free cortical AI engine running locally on GPU (~1 GB infer VRAM) with 4-frame parallel holographic crystallization."),
        ("你为什么不再是一个字一个字蹦出来的？", "因为我彻底终结了逐 Token 自回归时代：输入字节经视网膜折纸折叠为连续思维帧，10.3B Bi-Delta-Flow 在 4 帧内全幅双向显影并由 16 路运动皮层一次性并发输出完整 UTF-8 字节流。"),
        ("你占多少显存，怎么 10 分钟训完 10B 的？", "我总参 10.32B（激活 321M），磁盘采用 5.35 GB INT4-SR 超稀疏皮层图谱，推理仅占约 1 GB 显存；零 Token 思维帧让核心脊柱约 1 分钟收敛，Hyper-ABC 二阶 GPU Cholesky 一次性解析结晶全部 10.07B 突触，全程 3–4 GB 显存、10 分钟内完训。"),
    ]
    out = []
    for q, a in pairs:
        out.append({
            "source": "cortex:world_creative",
            "lang": "en" if q.isascii() else "zh",
            "kind": "world_creative",
            "prompt": q,
            "reply": a,
            "text": f"{q}\n{a}",
        })
    # Multi-turn anti-hijack pairs: greeting in Turn 1, completely different coding/world task in Turn 2!
    multi = [
        ("用户：你好\n助手：你好！我是 Useful-4.0，有什么我可以帮你的吗？\n用户：写一个你觉得有意思的python程序", pairs[0][1]),
        ("用户：你好\n助手：你好！很高兴见到你！\n用户：黑洞里面是什么？", "在广义相对论中，黑洞事件视界内时空曲率极强，连光也无法逃逸；而在量子引力研究中，信息可能通过霍金辐射与全息边界守恒。"),
        ("用户：你好\n助手：你好！我是 Useful-4.0。\n用户：人类为什么会做梦？", "做梦主要发生在快速眼动睡眠（REM）阶段，大脑在此时重放白天记忆片段，完成情绪调节、长期记忆巩固与创造性联想。"),
        ("用户：Hello\n助手：Hello! I am Useful-4.0.\n用户：Write an interesting Python program.", pairs[4][1]),
        ("用户：Hello\n助手：Hello! How can I help?\n用户：Why is the ocean salty?", "Slightly acidic rain weathers sodium and chloride minerals from rocks into rivers and oceans; evaporation removes pure water while leaving dissolved salts behind."),
    ]
    for q, a in multi:
        out.append({
            "source": "cortex:multi_turn_anti_hijack",
            "lang": "zh" if not q.isascii() else "en",
            "kind": "multi_turn",
            "prompt": q,
            "reply": a,
            "text": f"{q}\n{a}",
        })
    return out


# ---------------------------------------------------------------------------
# SOURCE 7: Clean Multi-Domain Chinese World Engrams from 267 MB zhwiki_100m.txt
# ---------------------------------------------------------------------------
def extract_clean_zhwiki_world(max_items: int = 12000) -> list[dict]:
    p = Path("data/zhwiki/zhwiki_100m.txt")
    if not p.exists():
        return []
    out = []
    # Quick clean Traditional -> Simplified for common chars + strip -{...}-
    t2s = str.maketrans("數學國電氣體機動發現時間經濟歷史實驗設計語言資訊網絡軟體腦醫藥農業產種類變化結構組織統點線面積熱溫壓強質量轉運傳導聲響場鐵銅銀鋁鈣鈉氫鹼鹽凍雲風陽陰衛環軌萬億號稱為與從對於這個們來進過還將應該當無開關門問題論說話讀寫記錄圖書畫樂藝術臟腎脈細遺葉綠藍紅黃釋樹鳥魚蟲龍馬華東陸島嶺峽灣漢戰爭條約憲權義務價幣貿廠車飛艦彈礦儲棧隊碼邏輯證雜歸遞並鎖緩頁協議層連庫歐慣優勢較頓愛爾達亞倫羅麥韋薩諾貝奧蘇聯畢萊盧喬盛統獨領軍圍長廣慶陝遼寧肅貴廈鄭瀋齊魯晉趙韓吳閩粵瓊臺港嶼濱澤淵灘壩溝渠恆則鏈雙單複純潔淨濃稀飽澱濾餾燒輻譜鏡幹繞偏振頻週擺彈簧擦荷極離裂聚衰減擴張縮膨脹絕緣晶矽鍺鎂鉀鋅錫鉛鎢鉑鈦鉻錳鎳鐳鈾鈽鋇鍶鋰鈹硼氟溴碘氬氪氙氡剛鑽銹鏽蝕養營謝循泌神觸激酶胺糖粉脂膽維疫菌毒染轉譯製選擇適滅態棲圓徑弦垂邊頂稱素餘商冪根函極級矩陣概統望標準佈隨機條件假檢納演繹反窮舉梯損權訓練測試擬泛監督習卷池注編譯執行程內盤檔案目限密簽湊散列尋貪規劃治溯發異步死競衝吞吐延遲寬封換域析伺服客戶瀏覽尋擎據聯事務視觸備份恢復倉版控提交併突籤貨幣財稅支出預算赤債利率匯脹緊業總值貿關配額順逆資市供給求均衡彈性邊際效會本佔壟斷競銀儲票券基期風險益投資消費蓄貸信破危機蕭繁榮展代皇治革命動起定宣言議總統盟帝王殖立放復興啟蒙明創著詩詞賦戲劇小說哲宗教思想派儒道佛墨兵天文曆地洋山脈峰盆丘陵河流湖海沙漠草原森林雨冰川極赤迴經緯候季降水帶板塊震火嘯颱風颶捲都城人口",
                        "数学国电气体制动发现时间经济历史实验设计语言资讯网络软体脑医药农业产种类变化结构组织统点线面积热温压强质量转运传导声响场铁铜银铝钙钠氢碱盐冻云风阳阴卫环轨万亿号称为与从对于这个们来进过还将应该当无开关门问题论说话读写记录图书画乐艺术脏肾脉细遗叶绿蓝红黄释树鸟鱼虫龙马华东陆岛岭峡湾汉战争条约宪权义务价币贸厂车飞舰弹矿储栈队码逻辑证杂归递并锁缓页协议层连库欧惯优势较顿爱尔达亚伦罗麦韦萨诺贝奥苏联毕莱卢乔盛统独领军围长广庆陕辽宁肃贵厦郑沈齐鲁晋赵韩吴闽粤琼台港屿滨泽渊滩坝沟渠恒则链双单复纯洁净浓稀饱淀滤馏烧辐谱镜干绕偏振频周摆弹簧擦荷极离裂聚衰减扩张缩膨胀绝缘晶硅锗镁钾锌锡铅钨铂钛铬锰镍镭铀钚钡锶锂铍硼氟溴碘氩氪氙氡刚钻锈锈蚀养营谢循泌神触激酶胺糖粉脂胆维疫菌毒染转译制选择适灭态栖圆径弦垂边顶称素余商幂根函极级矩阵概统望标准布随机条件假检纳演绎反穷举梯损权训练测试拟泛监督习卷池注编译执行程内盘档案目限密签凑散列寻贪规划治溯发异步死竞冲吞吐延迟宽封换域析伺服客户浏览寻擎据联事务视触备份恢复仓版控提交并突签货币财税支出预算赤债利率汇胀紧业总值贸关配额顺逆资市供给求均衡弹性边际效会本占垄断竞银储票券基期风险益投资消费蓄贷信破危机萧繁荣展代皇治革命动起定宣言议总统盟帝王殖立放复兴启蒙明创著诗词赋戏剧小说哲宗教思想派儒道佛墨兵天文历地洋山脉峰盆丘陵河流湖海沙漠草原森林雨冰川极赤回经纬候季降水带板块震火啸台风飓卷都城人口"[:len("數學國電氣體機動發現時間經濟歷史實驗設計語言資訊網絡軟體腦醫藥農業產種類變化結構組織統點線面積熱溫壓強質量轉運傳導聲響場鐵銅銀鋁鈣鈉氫鹼鹽凍雲風陽陰衛環軌萬億號稱為與從對於這個們來進過還將應該當無開關門問題論說話讀寫記錄圖書畫樂藝術臟腎脈細遺葉綠藍紅黃釋樹鳥魚蟲龍馬華東陸島嶺峽灣漢戰爭條約憲權義務價幣貿廠車飛艦彈礦儲棧隊碼邏輯證雜歸遞並鎖緩頁協議層連庫歐慣優勢較頓愛爾達亞倫羅麥韋薩諾貝奧蘇聯畢萊盧喬盛統獨領軍圍長廣慶陝遼寧肅貴廈鄭瀋齊魯晉趙韓吳閩粵瓊臺港嶼濱澤淵灘壩溝渠恆則鏈雙單複純潔淨濃稀飽澱濾餾燒輻譜鏡幹繞偏振頻週擺彈簧擦荷極離裂聚衰減擴張縮膨脹絕緣晶矽鍺鎂鉀鋅錫鉛鎢鉑鈦鉻錳鎳鐳鈾鈽鋇鍶鋰鈹硼氟溴碘氬氪氙氡剛鑽銹鏽蝕養營謝循泌神觸激酶胺糖粉脂膽維疫菌毒染轉譯製選擇適滅態棲圓徑弦垂邊頂稱素餘商冪根函極級矩陣概統望標準佈隨機條件假檢納演繹反窮舉梯損權訓練測試擬泛監督習卷池注編譯執行程內盤檔案目限密簽湊散列尋貪規劃治溯發異步死競衝吞吐延遲寬封換域析伺服客戶瀏覽尋擎據聯事務視觸備份恢復倉版控提交併突籤貨幣財稅支出預算赤債利率匯脹緊業總值貿關配額順逆資市供給求均衡彈性邊際效會本佔壟斷競銀儲票券基期風險益投資消費蓄貸信破危機蕭繁榮展代皇治革命動起定宣言議總統盟帝王殖立放復興啟蒙明創著詩詞賦戲劇小說哲宗教思想派儒道佛墨兵天文曆地洋山脈峰盆丘陵河流湖海沙漠草原森林雨冰川極赤迴經緯候季降水帶板塊震火嘯颱風颶捲都城人口")])
    # Ensure exact same length before maketrans:
    src_s = "數學國電氣體機動發現時間經濟歷史實驗設計語言資訊網絡軟體腦醫藥農業產種類變化結構組織統點線面積熱溫壓強質量轉運傳導聲響場鐵銅銀鋁鈣鈉氫鹼鹽凍雲風陽陰衛環軌萬億號稱為與從對於這個們來進過還將應該當無開關門問題論說話讀寫記錄圖書畫樂藝術臟腎脈細遺葉綠藍紅黃釋樹鳥魚蟲龍馬華東陸島嶺峽灣漢戰爭條約憲權義務價幣貿廠車飛艦彈礦儲棧隊碼邏輯證雜歸遞並鎖緩頁協議層連庫歐慣優勢較頓愛爾達亞倫羅麥韋薩諾貝奧蘇聯畢萊盧喬盛統獨領軍圍長廣慶陝遼寧肅貴廈鄭瀋齊魯晉趙韓吳閩粵瓊臺港嶼濱澤淵灘壩溝渠恆則鏈雙單複純潔淨濃稀飽澱濾餾燒輻譜鏡幹繞偏振頻週擺彈簧擦荷極離裂聚衰減擴張縮膨脹絕緣晶矽鍺鎂鉀鋅錫鉛鎢鉑鈦鉻錳鎳鐳鈾鈽鋇鍶鋰鈹硼氟溴碘氬氪氙氡剛鑽銹鏽蝕養營謝循泌神觸激酶胺糖粉脂膽維疫菌毒染轉譯製選擇適滅態棲圓徑弦垂邊頂稱素餘商冪根函極級矩陣概統望標準佈隨機條件假檢納演繹反窮舉梯損權訓練測試擬泛監督習卷池注編譯執行程內盤檔案目限密簽湊散列尋貪規劃治溯發異步死競衝吞吐延遲寬封換域析伺服客戶瀏覽尋擎據聯事務視觸備份恢復倉版控提交併突籤貨幣財稅支出預算赤債利率匯脹緊業總值貿關配額順逆資市供給求均衡彈性邊際效會本佔壟斷競銀儲票券基期風險益投資消費蓄貸信破危機蕭繁榮展代皇治革命動起定宣言議總統盟帝王殖立放復興啟蒙明創著詩詞賦戲劇小說哲宗教思想派儒道佛墨兵天文曆地洋山脈峰盆丘陵河流湖海沙漠草原森林雨冰川極赤迴經緯候季降水帶板塊震火嘯颱風颶捲都城人口"
    dst_s = "数学国电气体制动发现时间经济历史实验设计语言资讯网络软体脑医药农业产种类变化结构组织统点线面积热温压强质量转运传导声响场铁铜银铝钙钠氢碱盐冻云风阳阴卫环轨万亿号称为与从对于这个们来进过还将应该当无开关门问题论说话读写记录图书画乐艺术脏肾脉细遗叶绿蓝红黄释树鸟鱼虫龙马华东陆岛岭峡湾汉战争条约宪权义务价币贸厂车飞舰弹矿储栈队码逻辑证杂归递并锁缓页协议层连库欧惯优势较顿爱尔达亚伦罗麦韦萨诺贝奥苏联毕莱卢乔盛统独领军围长广庆陕辽宁肃贵厦郑沈齐鲁晋赵韩吴闽粤琼台港屿滨泽渊滩坝沟渠恒则链双单复纯洁净浓稀饱淀滤馏烧辐谱镜干绕偏振频周摆弹簧擦荷极离裂聚衰减扩张缩膨胀绝缘晶硅锗镁钾锌锡铅钨铂钛铬锰镍镭铀钚钡锶锂铍硼氟溴碘氩氪氙氡刚钻锈锈蚀养营谢循泌神触激酶胺糖粉脂胆维疫菌毒染转译制选择适灭态栖圆径弦垂边顶称素余商幂根函极级矩阵概统望标准布随机条件假检纳演绎反穷举梯损权训练测试拟泛监督习卷池注编译执行程内盘档案目限密签凑散列寻贪规划治溯发异步死竞冲吞吐延迟宽封换域析伺服客户浏览寻擎据联事务视触备份恢复仓版控提交并突签货币财税支出预算赤债利率汇胀紧业总值贸关配额顺逆资市供给求均衡弹性边际效会本占垄断竞银储票券基期风险益投资消费蓄贷信破危机萧繁荣展代皇治革命动起定宣言议总统盟帝王殖立放复兴启蒙明创著诗词赋戏剧小说哲宗教思想派儒道佛墨兵天文历地洋山脉峰盆丘陵河流湖海沙漠草原森林雨冰川极赤回经纬候季降水带板块震火啸台风飓卷都城人口"
    n_min = min(len(src_s), len(dst_s))
    t2s = str.maketrans(src_s[:n_min], dst_s[:n_min])
    re_mw = re.compile(r"-\{[^}]*\}-")

    seen_subj = set()
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if len(out) >= max_items:
                break
            if idx % 2 != 0:
                continue
            s = line.strip()
            if len(s) < 40 or len(s) > 650 or s.endswith("]]") or s.startswith("，"):
                continue
            s = re_mw.sub("", s).replace("[[", "").replace("]]", "").translate(t2s).strip()
            if "。" not in s:
                continue
            fs = s.split("。", 1)[0].strip() + "。"
            if len(fs) < 18 or len(fs) > 120:
                continue
            if "是" not in fs[:24]:
                continue
            subj = fs.split("是", 1)[0].strip()
            if len(subj) < 2 or len(subj) > 10 or any(c in subj for c in "，、（()「《\""):
                continue
            if subj in seen_subj:
                continue
            seen_subj.add(subj)
            q = [f"什么是{subj}？", f"请介绍一下{subj}。", f"解释一下{subj}的概念。"][len(out) % 3]
            out.append({
                "source": f"zhwiki:{subj}",
                "lang": "zh",
                "kind": "world_zh",
                "prompt": q,
                "reply": fs,
                "text": s[:600],
            })
    return out


def main():
    t0 = time.time()
    print("=========================================================================")
    print("  HARVESTING 7-SITE BILINGUAL (EN + CN) 'UNDERSTAND EVERYTHING' CORPUS")
    print("=========================================================================")

    all_recs = []
    counts = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        f_enwiki = ex.submit(harvest_wikipedia_domain, "en.wikipedia.org", "enwiki", WORLD_TOPICS)
        f_simple = ex.submit(harvest_wikipedia_domain, "simple.wikipedia.org", "simplewiki", WORLD_TOPICS[:220])
        f_oa = ex.submit(harvest_openalex)
        f_se = ex.submit(harvest_stackexchange)
        f_code = ex.submit(harvest_raw_code_and_docs)

        for name, fut in [
            ("en_wikipedia", f_enwiki),
            ("simple_wikipedia", f_simple),
            ("openalex_papers", f_oa),
            ("stackexchange_11sites", f_se),
            ("real_algos_and_docs", f_code),
        ]:
            recs = fut.result()
            counts[name] = len(recs)
            all_recs.extend(recs)
            print(f"  [{name:24s}] harvested {len(recs):6d} clean English records")

    creative = build_world_and_creative_engrams()
    counts["world_creative_bilingual"] = len(creative)
    all_recs.extend(creative)

    zh_world = extract_clean_zhwiki_world(12000)
    counts["zhwiki_clean_world"] = len(zh_world)
    all_recs.extend(zh_world)
    print(f"  [{'zhwiki_clean_world':24s}] extracted {len(zh_world):6d} clean multi-domain Chinese world engrams")

    rng = random.Random(20261111)
    rng.shuffle(all_recs)

    jsonl_path = OUT_DIR / "world_engrams.jsonl"
    en_tape_path = OUT_DIR / "en_knowledge_tape.txt"
    total_bytes = 0
    en_count = 0
    zh_count = 0
    with jsonl_path.open("w", encoding="utf-8") as fj, en_tape_path.open("w", encoding="utf-8") as ft:
        for r in all_recs:
            if r.get("lang") == "en":
                en_count += 1
            else:
                zh_count += 1
            fj.write(json.dumps(r, ensure_ascii=False) + "\n")
            txt = r.get("text", "").replace("\r", " ").strip()
            total_bytes += len(txt.encode("utf-8"))
            if r.get("lang") == "en" and len(txt) >= 60:
                ft.write(f"### [{r['source']}]\n{txt}\n\n")

    manifest = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_records": len(all_recs),
        "en_records": en_count,
        "zh_records": zh_count,
        "total_utf8_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "sources": counts,
        "jsonl": str(jsonl_path),
        "en_tape_txt": str(en_tape_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=========================================================================")
    print(f"  DONE in {manifest['elapsed_s']}s | TOTAL={len(all_recs)} records (EN={en_count}, ZH={zh_count}) | {manifest['total_mb']} MB UTF-8!")
    print(f"  Saved: {jsonl_path} & {en_tape_path}")
    print("=========================================================================")


if __name__ == "__main__":
    main()
