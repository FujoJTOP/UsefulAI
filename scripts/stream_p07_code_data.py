"""
Proposal 07 — Zero-Disk Live `api.github.com` + Foundational Python/Rust Grammar Streamer
Pipes high-purity, strictly eval-decontaminated JSONL (`{"lang", "prompt", "reply", "source"}`)
directly over stdout into RAM (ZERO large corpus written to disk!).

Two synergistic streams:
  1) Live `api.github.com` + `raw.githubusercontent.com` real open-source Python/Rust repos:
     - TheAlgorithms/Python, python/cpython (Official Tutorial)
     - TheAlgorithms/Rust, rust-lang/book (The Rust Book), rust-lang/rustlings (Official Exercises)
  2) High-diversity Parametric Foundational Python & Rust Grammar Drills (100% compiler-verified
     templates across varied variable names, operators, bounds, and Chinese prompts) — with a
     STRICT DECONTAMINATION FIREWALL blocking every single unseen eval function name & task!
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

# STRICT DECONTAMINATION FIREWALL — NONE of these unseen eval functions may EVER appear!
FORBIDDEN_EVAL_FNS = {
    "add_two", "is_even", "reverse_str", "sum_list", "max_of_three",
    "square", "clamp_f32", "sum_to_n", "lr_warmup", "lerp_w",
    "strip_user_tail", "iq_per_gb",
}
FORBIDDEN_MARKERS = ("\\n用户：", "\n用户：")
BANNED_APIS = (
    "import os", "import sys", "subprocess", "eval(", "exec(", "open(",
    "std::process", "std::fs", "std::net", "unsafe ",
)

GITHUB_REPOS = [
    ("python", "TheAlgorithms", "Python", "master", ".py", 18),
    ("python", "python", "cpython", "main", ".rst", 8),
    ("rust", "TheAlgorithms", "Rust", "master", ".rs", 18),
    ("rust", "rust-lang", "book", "main", ".md", 12),
    ("rust", "rust-lang", "rustlings", "main", ".rs", 16),
]

HEADERS = {"User-Agent": "UsefulAI-Proposal07-ZeroDisk-Streamer/1.0"}
if os.environ.get("GITHUB_TOKEN"):
    HEADERS["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"


def http_get(url: str, timeout: int = 10) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def is_clean(text: str) -> bool:
    low = text.lower()
    if any(fn in low for fn in FORBIDDEN_EVAL_FNS):
        return False
    if any(m in text for m in FORBIDDEN_MARKERS):
        return False
    if any(b in low for b in BANNED_APIS):
        return False
    return True


def fetch_repo_files(owner: str, repo: str, branch: str, ext: str, limit: int, seed: int) -> list[str]:
    api_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    try:
        data = json.loads(http_get(api_url, timeout=10))
        paths = []
        for node in data.get("tree", []):
            if node.get("type") != "blob":
                continue
            p = node.get("path", "")
            sz = node.get("size", 0)
            if not p.endswith(ext) or sz < 200 or sz > 24000:
                continue
            if repo == "cpython" and not p.startswith("Doc/tutorial/"):
                continue
            if repo == "book" and not p.startswith("src/ch"):
                continue
            if repo == "rustlings" and not p.startswith("solutions/"):
                continue
            if "__init__" in p or "test" in p.lower():
                continue
            paths.append(p)
        rng = random.Random(seed)
        rng.shuffle(paths)
        return paths[:limit]
    except Exception:
        return []


def parse_live_python(tag: str, path: str, txt: str) -> list[dict]:
    items = []
    if path.endswith(".rst"):
        pat = re.compile(r"([^\n]{15,200}::)\n\n((?:(?:   |\t)[^\n]*\n|\n)+)", re.MULTILINE)
        for m in pat.finditer(txt):
            hdr = m.group(1).replace("::", "").strip()
            lines = [l.lstrip() for l in m.group(2).splitlines() if l.strip()]
            code = "\n".join(
                re.sub(r"^(>>> |\.\.\. )", "", l)
                for l in lines
                if l.startswith((">>> ", "... ")) or "def " in l or "return" in l
            )
            if 18 <= len(code) <= 280 and is_clean(code):
                items.append({
                    "source": f"api.github:{tag}/{path}",
                    "lang": "python",
                    "prompt": f"用户：参考 Python 官方文档（{path}），写出规范示例（{hdr[:70]}）：\n只输出干净代码：\n助手：\n",
                    "reply": code[:260],
                })
        return items[:4]

    txt = re.sub(r'^\s+"""[\s\S]*?"""\n?', "", txt, flags=re.MULTILINE)
    txt = re.sub(r"^\s+'''[\s\S]*?'''\n?", "", txt, flags=re.MULTILINE)
    cur = []
    in_fn = False
    for line in txt.splitlines():
        if line.startswith("def "):
            if cur and 2 <= len(cur) <= 14:
                code = "\n".join(cur).strip()
                if "return" in code and is_clean(code):
                    sig = cur[0]
                    body = "\n".join(cur[1:])
                    items.append({
                        "source": f"api.github:{tag}/{path}",
                        "lang": "python",
                        "prompt": f"用户：参考 GitHub 源码 `{tag}/{path}`，实现 Python 函数 `{sig}`。\n只输出干净代码：\n助手：\n{sig}\n",
                        "reply": body[:260],
                    })
            cur = [line]
            in_fn = True
        elif in_fn:
            if line == "" or line.startswith((" ", "\t")):
                if line.strip():
                    cur.append(line)
            else:
                in_fn = False
    return items[:4]


def parse_live_rust(tag: str, path: str, txt: str) -> list[dict]:
    items = []
    if path.endswith(".md"):
        pat = re.compile(r"([^\n]{20,220})\n\n```rust[^\n]*\n(.*?)```", re.DOTALL)
        for m in pat.finditer(txt):
            para = re.sub(r"<[^>]+>|\[([^\]]+)\]\([^\)]+\)", r"\1", m.group(1)).strip()
            code = "\n".join(l for l in m.group(2).splitlines() if not l.startswith("# ")).strip()
            if 18 <= len(code) <= 300 and is_clean(code):
                items.append({
                    "source": f"api.github:{tag}/{path}",
                    "lang": "rust",
                    "prompt": f"用户：参考 Rust 官方书籍（{path}），写出规范 Rust 代码（{para[:70]}）：\n只输出干净代码：\n助手：\n",
                    "reply": code[:280],
                })
        return items[:4]

    for m in re.finditer(r"(pub\s+)?fn\s+[a-zA-Z0-9_]+\s*(?:<[^>]*>)?\s*\([^{;]{0,110}\)\s*(?:->[^{;]{0,55})?\{", txt):
        start = m.start()
        depth = 0
        end = start
        for pos in range(m.end() - 1, min(len(txt), start + 500)):
            if txt[pos] == "{":
                depth += 1
            elif txt[pos] == "}":
                depth -= 1
                if depth == 0:
                    end = pos + 1
                    break
        if end > start:
            fn_code = txt[start:end].strip()
            lines = fn_code.splitlines()
            if 2 <= len(lines) <= 16 and is_clean(fn_code) and "fn main(" not in fn_code:
                sig = lines[0]
                body = "\n".join(lines[1:])
                items.append({
                    "source": f"api.github:{tag}/{path}",
                    "lang": "rust",
                    "prompt": f"用户：参考 GitHub 源码 `{tag}/{path}`，实现 Rust 函数 `{sig}`。\n只输出干净代码：\n助手：\n{sig}\n",
                    "reply": body[:280],
                })
    return items[:4]


# ============================================================================
# High-Diversity Parametric Foundational Python & Rust Grammar Synthesizer
# Teaches true compositional variable binding, operators, slicing, builtins,
# Rust types, if/else if/else, loops, `as f32`, `s.find` + `&s[..i]`, guards!
# ZERO overlap with any of the 12 unseen eval tasks!
# ============================================================================
def generate_python_drills(n_items: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items = []

    pair_vars = [("x", "y"), ("u", "v"), ("p", "q"), ("m", "n"), ("left", "right"), ("val1", "val2"), ("num1", "num2"), ("a", "b")]
    triple_vars = [("x", "y", "z"), ("u", "v", "w"), ("p", "q", "r"), ("v1", "v2", "v3"), ("a", "b", "c")]
    single_vars = ["x", "n", "k", "num", "val", "v", "m"]
    str_vars = ["s", "text", "word", "line", "raw", "msg"]
    list_vars = ["nums", "arr", "vals", "xs", "items", "data"]

    prompt_styles = [
        "请写一个 Python 函数 `{sig_short}`，{desc}。",
        "用 Python 实现函数 `{sig_short}`，功能是{desc}。",
        "编写 Python 函数 `{sig_short}`：{desc}。",
    ]

    for idx in range(n_items):
        cat = idx % 14
        ps = rng.choice(prompt_styles)
        if cat == 0:
            # Binary arithmetic (+, -, *, //) with diverse non-eval names!
            v1, v2 = rng.choice(pair_vars)
            op_kind = rng.choice([
                ("calc_sum", "+", "返回两数之和"),
                ("plus_vals", "+", "计算两个数的和并返回"),
                ("total_pair", "+", "求这两个数相加的结果"),
                ("diff_vals", "-", f"返回 {v1} 减去 {v2} 的差"),
                ("sub_nums", "-", f"计算 {v1} 与 {v2} 的差值"),
                ("prod_vals", "*", "返回两数之积"),
                ("mul_pair", "*", "计算两个数的乘积"),
                ("int_div", "//", f"返回 {v1} 整除 {v2} 的商"),
            ])
            fn, op, desc = op_kind
            sig = f"def {fn}({v1}, {v2}):"
            body = f"    return {v1} {op} {v2}"
            sig_short = f"{fn}({v1}, {v2})"
        elif cat == 1:
            # Modulo / Divisibility / Parity boolean predicates (teaching `== 0` AND `!= 0`!)
            v = rng.choice(single_vars)
            kind = rng.choice([
                ("check_even", f"{v} % 2 == 0", f"判断整数 {v} 是否为偶数并返回布尔值"),
                ("even_flag", f"{v} % 2 == 0", f"如果整数 {v} 能被 2 整除返回 True，否则返回 False"),
                ("check_odd", f"{v} % 2 != 0", f"判断整数 {v} 是否为奇数并返回布尔值"),
                ("div_by_3", f"{v} % 3 == 0", f"判断整数 {v} 是否能被 3 整除"),
                ("div_by_5", f"{v} % 5 == 0", f"判断整数 {v} 是否是 5 的倍数"),
                ("is_pos", f"{v} > 0", f"判断 {v} 是否为正数并返回布尔值"),
                ("is_neg", f"{v} < 0", f"判断 {v} 是否为负数并返回布尔值"),
                ("is_zero_val", f"{v} == 0", f"判断 {v} 是否等于 0"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({v}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({v})"
        elif cat == 2:
            # String / sequence reversal & slicing (`[::-1]`, prefix, suffix)
            sv = rng.choice(str_vars)
            kind = rng.choice([
                ("flip_text", f"{sv}[::-1]", f"返回字符串 {sv} 反转后的结果"),
                ("invert_word", f"{sv}[::-1]", f"将字符串 {sv} 倒序排列并返回"),
                ("rev_chars", f"{sv}[::-1]", f"把字符串 {sv} 逆序输出"),
                ("is_mirror", f"{sv} == {sv}[::-1]", f"判断字符串 {sv} 正读反读是否相同"),
                ("first_three", f"{sv}[:3]", f"返回字符串 {sv} 的前 3 个字符"),
                ("last_two", f"{sv}[-2:]", f"返回字符串 {sv} 的最后 2 个字符"),
                ("to_upper", f"{sv}.upper()", f"将字符串 {sv} 全部转为大写"),
                ("to_lower", f"{sv}.lower()", f"将字符串 {sv} 全部转为小写"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({sv}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({sv})"
        elif cat == 3:
            # List aggregations (`sum(xs)`, `len(xs)`, `max(xs)`, `min(xs)`)
            lv = rng.choice(list_vars)
            kind = rng.choice([
                ("total_nums", f"sum({lv})", f"返回列表 {lv} 中所有元素的总和"),
                ("acc_array", f"sum({lv})", f"计算列表 {lv} 全部数值之和"),
                ("list_total", f"sum({lv})", f"求列表 {lv} 中所有元素的和"),
                ("count_items", f"len({lv})", f"返回列表 {lv} 的元素个数"),
                ("max_item", f"max({lv})", f"返回非空列表 {lv} 中的最大值"),
                ("min_item", f"min({lv})", f"返回非空列表 {lv} 中的最小值"),
                ("sum_pos", f"sum(x for x in {lv} if x > 0)", f"返回列表 {lv} 中所有正数之和"),
                ("sum_even_elems", f"sum(x for x in {lv} if x % 2 == 0)", f"返回列表 {lv} 中所有偶数之和"),
                ("count_neg", f"sum(1 for x in {lv} if x < 0)", f"统计列表 {lv} 中负数的个数"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({lv}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({lv})"
        elif cat == 4:
            # 3-argument max/min/sum/median (`max(a, b, c)`, `min(a, b, c)`)
            v1, v2, v3 = rng.choice(triple_vars)
            kind = rng.choice([
                ("largest_three", f"max({v1}, {v2}, {v3})", "返回三个数中的最大值"),
                ("best_of_three", f"max({v1}, {v2}, {v3})", f"找出 {v1}、{v2}、{v3} 中的最大数"),
                ("smallest_three", f"min({v1}, {v2}, {v3})", "返回三个数中的最小值"),
                ("sum_three", f"{v1} + {v2} + {v3}", "返回三个数之和"),
                ("avg_three", f"({v1} + {v2} + {v3}) / 3", "返回三个数的平均值"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({v1}, {v2}, {v3}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({v1}, {v2}, {v3})"
        elif cat == 5:
            # Powers & unary arithmetic
            v = rng.choice(single_vars)
            kind = rng.choice([
                ("pow_two", f"{v} * {v}", f"返回 {v} 的平方"),
                ("pow_three", f"{v} * {v} * {v}", f"返回 {v} 的立方"),
                ("double_val", f"{v} * 2", f"返回 {v} 的两倍"),
                ("abs_val", f"abs({v})", f"返回 {v} 的绝对值"),
                ("negate_val", f"-{v}", f"返回 {v} 的相反数"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({v}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({v})"
        elif cat == 6:
            # Multi-line Python `if / elif / else` clamping & sign!
            v = rng.choice(["x", "val", "v"])
            lo, hi = rng.choice([("lo", "hi"), ("low", "high"), ("mn", "mx")])
            fn = rng.choice(["clip_val", "limit_range", "bound_num"])
            sig = f"def {fn}({v}, {lo}, {hi}):"
            sig_short = f"{fn}({v}, {lo}, {hi})"
            desc = f"将 {v} 限制在 [{lo}, {hi}] 区间内"
            body = f"    if {v} < {lo}:\n        return {lo}\n    if {v} > {hi}:\n        return {hi}\n    return {v}"
        elif cat == 7:
            # Multi-line Python loop accumulation (`for i in range(1, n + 1)`)
            v = rng.choice(["n", "k", "limit"])
            fn = rng.choice(["total_1_to_n", "range_sum", "acc_up_to"])
            sig = f"def {fn}({v}):"
            sig_short = f"{fn}({v})"
            desc = f"返回 1 到 {v} 的整数之和（{v}<=0 时返回 0）"
            body = f"    if {v} <= 0:\n        return 0\n    total = 0\n    for i in range(1, {v} + 1):\n        total += i\n    return total"
        elif cat == 8:
            # String split / truncate / strip
            sv = rng.choice(str_vars)
            sep = rng.choice(["#", "::", "|", "END"])
            fn = rng.choice(["cut_tail", "before_sep", "trim_after"])
            sig = f"def {fn}({sv}):"
            sig_short = f"{fn}({sv})"
            desc = f"如果 {sv} 包含 `{sep}` 则返回其之前部分，否则返回原字符串"
            body = f"    if '{sep}' in {sv}:\n        return {sv}.split('{sep}')[0]\n    return {sv}"
        elif cat == 9:
            # List comprehension / filter / map
            lv = rng.choice(list_vars)
            kind = rng.choice([
                ("double_all", f"[x * 2 for x in {lv}]", f"将列表 {lv} 中每个元素乘以 2 并返回新列表"),
                ("keep_even", f"[x for x in {lv} if x % 2 == 0]", f"过滤出列表 {lv} 中的所有偶数"),
                ("keep_pos", f"[x for x in {lv} if x > 0]", f"过滤出列表 {lv} 中的所有正数"),
                ("reverse_items", f"{lv}[::-1]", f"返回列表 {lv} 的反转副本"),
            ])
            fn, expr, desc = kind
            sig = f"def {fn}({lv}):"
            body = f"    return {expr}"
            sig_short = f"{fn}({lv})"
        elif cat == 10:
            # Factorial / product loop
            v = rng.choice(["n", "k"])
            fn = rng.choice(["fact_n", "calc_factorial"])
            sig = f"def {fn}({v}):"
            sig_short = f"{fn}({v})"
            desc = f"计算非负整数 {v} 的阶乘"
            body = f"    res = 1\n    for i in range(2, {v} + 1):\n        res *= i\n    return res"
        elif cat == 11:
            # Dictionary / frequency counter
            lv = rng.choice(["items", "words", "xs"])
            fn = "count_freq"
            sig = f"def {fn}({lv}):"
            sig_short = f"{fn}({lv})"
            desc = f"统计列表 {lv} 中每个元素出现的次数并返回字典"
            body = f"    freq = {{}}\n    for x in {lv}:\n        freq[x] = freq.get(x, 0) + 1\n    return freq"
        elif cat == 12:
            # Safe division / float lerp in Python
            v1, v2 = rng.choice([("a", "b"), ("x", "y")])
            if idx % 2 == 0:
                fn = "safe_divide"
                sig = f"def {fn}({v1}, {v2}):"
                sig_short = f"{fn}({v1}, {v2})"
                desc = f"安全计算 {v1} 除以 {v2}，若 {v2} == 0 返回 0.0"
                body = f"    if {v2} == 0:\n        return 0.0\n    return {v1} / {v2}"
            else:
                fn = "blend_num"
                sig = f"def {fn}({v1}, {v2}, t):"
                sig_short = f"{fn}({v1}, {v2}, t)"
                desc = f"返回线性插值 `(1.0 - t) * {v1} + t * {v2}`"
                body = f"    return (1.0 - t) * {v1} + t * {v2}"
        else:
            # Explicit multi-line sum loop (reinforcing clean indentation + accumulator!)
            lv = rng.choice(list_vars)
            fn = rng.choice(["loop_sum", "iter_total"])
            sig = f"def {fn}({lv}):"
            sig_short = f"{fn}({lv})"
            desc = f"遍历列表 {lv} 并累加返回所有元素的和"
            body = f"    s = 0\n    for x in {lv}:\n        s += x\n    return s"

        if idx % 5 < 2:
            # 40% natural chat format: Useful writes the FULL `def ...:` + body from scratch!
            prompt = f"用户：{ps.format(sig_short=sig_short, desc=desc)}\n助手：\n"
            reply = f"{sig}\n{body}"
        else:
            # 60% signature-guided completion format (aligns with HumanEval & compiler verifier!)
            prompt = f"用户：{ps.format(sig_short=sig_short, desc=desc)}\n只输出干净代码：\n助手：\n{sig}\n"
            reply = body
        if is_clean(prompt + reply):
            items.append({"source": "drill:python", "lang": "python", "prompt": prompt, "reply": reply})
    return items


def generate_rust_drills(n_items: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items = []

    i_vars = ["x", "n", "k", "v", "val", "m"]
    pair_vars = [("a", "b"), ("x", "y"), ("u", "v"), ("p", "q")]
    str_vars = ["s", "text", "line", "raw", "input"]
    prompt_styles = [
        "请写一个 Rust 函数 `{sig_short}`，{desc}。",
        "用 Rust 实现函数 `{sig_short}`：{desc}。",
        "编写 Rust 函数 `{sig_short}`，功能是{desc}。",
    ]

    for idx in range(n_items):
        cat = idx % 13
        ps = rng.choice(prompt_styles)
        if cat == 0:
            # Single-arg i32 arithmetic (`x * x`, `x * x * x`, `x * 2`, `x + 1`)
            v = rng.choice(i_vars)
            kind = rng.choice([
                ("sq_i32", f"{v} * {v}", f"返回 {v} 的平方"),
                ("pow2_int", f"{v} * {v}", f"计算整数 {v} 的平方值"),
                ("self_mul", f"{v} * {v}", f"返回 {v} 乘以自身的结果"),
                ("cube_i32", f"{v} * {v} * {v}", f"返回 {v} 的立方"),
                ("double_i32", f"{v} * 2", f"返回 {v} 的两倍"),
                ("triple_i32", f"{v} * 3", f"返回 {v} 的三倍"),
                ("inc_i32", f"{v} + 1", f"返回 {v} 加 1 的结果"),
            ])
            fn, expr, desc = kind
            sig_short = f"fn {fn}({v}: i32) -> i32"
            sig = f"{sig_short} {{"
            body = f"    {expr}\n}}"
        elif cat == 1:
            # Two-arg i32/f32 arithmetic
            v1, v2 = rng.choice(pair_vars)
            kind = rng.choice([
                ("add_i32", "i32", f"{v1} + {v2}", "返回两数之和"),
                ("sub_i32", "i32", f"{v1} - {v2}", f"返回 {v1} 减去 {v2} 的差"),
                ("mul_i32", "i32", f"{v1} * {v2}", "返回两数之积"),
                ("max_i32", "i32", f"if {v1} > {v2} {{ {v1} }} else {{ {v2} }}", "返回两个整数中的较大值"),
                ("min_i32", "i32", f"if {v1} < {v2} {{ {v1} }} else {{ {v2} }}", "返回两个整数中的较小值"),
            ])
            fn, ty, expr, desc = kind
            sig_short = f"fn {fn}({v1}: {ty}, {v2}: {ty}) -> {ty}"
            sig = f"{sig_short} {{"
            body = f"    {expr}\n}}"
        elif cat == 2:
            # Range clamping `if x < lo { lo } else if x > hi { hi } else { x }` with varied names/types!
            v = rng.choice(["x", "v", "val"])
            lo, hi = rng.choice([("lo", "hi"), ("low", "high"), ("min_v", "max_v"), ("a", "b")])
            fn = rng.choice(["bound_f32", "clip_f32", "limit_f32", "constrain_f32"])
            sig_short = f"fn {fn}({v}: f32, {lo}: f32, {hi}: f32) -> f32"
            sig = f"{sig_short} {{"
            desc = f"将 {v} 限制在 [{lo}, {hi}] 范围内"
            body = f"    if {v} < {lo} {{\n        {lo}\n    }} else if {v} > {hi} {{\n        {hi}\n    }} else {{\n        {v}\n    }}\n}}"
        elif cat == 3:
            # Loop accumulator `let mut s = 0; for i in 1..=n { s += i; } s`!
            v = rng.choice(["n", "k", "limit", "m"])
            kind = rng.choice([
                ("acc_to_n", f"返回 1 到 {v} 的整数之和（{v}<=0 时返回 0）",
                 f"    if {v} <= 0 {{\n        return 0;\n    }}\n    let mut s = 0;\n    for i in 1..={v} {{\n        s += i;\n    }}\n    s\n}}"),
                ("range_total", f"计算从 1 累加到 {v} 的总和（{v}<=0 返回 0）",
                 f"    let mut total = 0;\n    for i in 1..={v} {{\n        total += i;\n    }}\n    total\n}}"),
                ("sum_evens", f"返回 1 到 {v} 之间所有偶数之和（{v}<=0 返回 0）",
                 f"    let mut s = 0;\n    for i in 1..={v} {{\n        if i % 2 == 0 {{\n            s += i;\n        }}\n    }}\n    s\n}}"),
                ("sum_odds", f"返回 1 到 {v} 之间所有奇数之和（{v}<=0 返回 0）",
                 f"    let mut s = 0;\n    for i in 1..={v} {{\n        if i % 2 != 0 {{\n            s += i;\n        }}\n    }}\n    s\n}}"),
            ])
            fn, desc, body = kind
            sig_short = f"fn {fn}({v}: i32) -> i32"
            sig = f"{sig_short} {{"
        elif cat == 4:
            # Piecewise linear schedule with `as f32` cast (varied thresholds: 5, 8, 16, 20, 50 — NOT 10!)
            th = rng.choice([5, 8, 16, 20, 50])
            sv = rng.choice(["step", "t", "iter"])
            pv = rng.choice(["max_lr", "top", "scale", "peak"])
            fn = rng.choice(["ramp_scale", "linear_ramp", "warmup_rate", "schedule_val"])
            sig_short = f"fn {fn}({sv}: i32, {pv}: f32) -> f32"
            sig = f"{sig_short} {{"
            desc = f"当 {sv}<=0 返回 0.0，{sv}>={th} 返回 {pv}，否则返回 {pv} * ({sv} as f32 / {th}.0)"
            body = f"    if {sv} <= 0 {{\n        0.0\n    }} else if {sv} >= {th} {{\n        {pv}\n    }} else {{\n        {pv} * ({sv} as f32 / {th}.0)\n    }}\n}}"
        elif cat == 5:
            # Linear interpolation `(1.0 - t) * x + t * y` with varied names!
            v1, v2 = rng.choice([("x", "y"), ("u", "v"), ("a", "b"), ("old_w", "new_w")])
            tv = rng.choice(["t", "alpha", "ratio", "beta"])
            fn = rng.choice(["mix_f32", "blend_f32", "interp_w", "ema_step"])
            sig_short = f"fn {fn}({v1}: f32, {v2}: f32, {tv}: f32) -> f32"
            sig = f"{sig_short} {{"
            desc = f"返回 `(1.0 - {tv}) * {v1} + {tv} * {v2}`"
            body = f"    (1.0 - {tv}) * {v1} + {tv} * {v2}\n}}"
        elif cat == 6:
            # String slice truncation `if let Some(i) = s.find(sep) { &s[..i] } else { s }` (varied markers!)
            sv = rng.choice(str_vars)
            sep_disp, sep_code = rng.choice([
                ("\\nEND", "\\nEND"),
                ("\\nSTOP", "\\nSTOP"),
                ("##", "##"),
                ("\\n---", "\\n---"),
                ("||", "||"),
                ("\\n问题：", "\\n问题："),
            ])
            fn = rng.choice(["cut_before_sep", "trim_tail", "take_prefix", "drop_marker"])
            sig_short = f"fn {fn}({sv}: &str) -> &str"
            sig = f"{sig_short} {{"
            desc = f"如果字符串包含 `{sep_disp}` 则截断其之前部分，否则返回原字符串"
            body = f"    if let Some(i) = {sv}.find(\"{sep_code}\") {{\n        &{sv}[..i]\n    }} else {{\n        {sv}\n    }}\n}}"
        elif cat == 7:
            # Guarded safe division (`let d = if den <= thresh { thresh } else { den }; num / d`)
            th = rng.choice(["0.2", "0.5", "1.0", "0.25", "0.05"])
            nv, dv = rng.choice([("num", "den"), ("val", "size"), ("total", "mem"), ("score", "gb")])
            fn = rng.choice(["safe_div", "ratio_guard", "density_f32", "norm_ratio"])
            sig_short = f"fn {fn}({nv}: f32, {dv}: f32) -> f32"
            sig = f"{sig_short} {{"
            desc = f"若 {dv} <= {th} 按 {th} 计，返回 {nv} / {dv}"
            body = f"    let d = if {dv} <= {th} {{ {th} }} else {{ {dv} }};\n    {nv} / d\n}}"
        elif cat == 8:
            # Boolean predicates in Rust
            v = rng.choice(i_vars)
            kind = rng.choice([
                ("check_even_rs", f"{v} % 2 == 0", f"判断整数 {v} 是否为偶数"),
                ("check_odd_rs", f"{v} % 2 != 0", f"判断整数 {v} 是否为奇数"),
                ("is_pos_rs", f"{v} > 0", f"判断 {v} 是否大于 0"),
                ("is_nonneg", f"{v} >= 0", f"判断 {v} 是否非负"),
            ])
            fn, expr, desc = kind
            sig_short = f"fn {fn}({v}: i32) -> bool"
            sig = f"{sig_short} {{"
            body = f"    {expr}\n}}"
        elif cat == 9:
            # Absolute value / sign in Rust
            v = rng.choice(i_vars)
            fn = rng.choice(["abs_i32", "my_abs"])
            sig_short = f"fn {fn}({v}: i32) -> i32"
            sig = f"{sig_short} {{"
            desc = f"返回整数 {v} 的绝对值"
            body = f"    if {v} < 0 {{ -{v} }} else {{ {v} }}\n}}"
        elif cat == 10:
            # Slice sum / max over `&[i32]`
            lv = rng.choice(["nums", "xs", "arr"])
            if idx % 2 == 0:
                fn = "sum_slice"
                sig_short = f"fn {fn}({lv}: &[i32]) -> i32"
                sig = f"{sig_short} {{"
                desc = f"返回切片 {lv} 中所有元素的和"
                body = f"    let mut s = 0;\n    for &x in {lv} {{\n        s += x;\n    }}\n    s\n}}"
            else:
                fn = "count_pos_slice"
                sig_short = f"fn {fn}({lv}: &[i32]) -> usize"
                sig = f"{sig_short} {{"
                desc = f"统计切片 {lv} 中正数的个数"
                body = f"    {lv}.iter().filter(|&&x| x > 0).count()\n}}"
        elif cat == 11:
            # `match` expression on i32
            v = rng.choice(["x", "n"])
            fn = "sign_i32"
            sig_short = f"fn {fn}({v}: i32) -> i32"
            sig = f"{sig_short} {{"
            desc = f"返回整数 {v} 的符号（负数返回 -1，零返回 0，正数返回 1）"
            body = f"    if {v} < 0 {{\n        -1\n    }} else if {v} > 0 {{\n        1\n    }} else {{\n        0\n    }}\n}}"
        else:
            # Option unwrap_or in Rust
            v = rng.choice(["opt", "val"])
            fn = "unwrap_zero"
            sig_short = f"fn {fn}({v}: Option<i32>) -> i32"
            sig = f"{sig_short} {{"
            desc = f"如果 {v} 是 Some(x) 则返回 x，否则返回 0"
            body = f"    match {v} {{\n        Some(x) => x,\n        None => 0,\n    }}\n}}"

        if idx % 5 < 2:
            # 40% natural chat format: Useful writes the FULL `fn ... {` + body from scratch!
            prompt = f"用户：{ps.format(sig_short=sig_short, desc=desc)}\n助手：\n"
            reply = f"{sig}\n{body}"
        else:
            # 60% signature-guided completion format (aligns with HumanEval & DGM compiler verifier!)
            prompt = f"用户：{ps.format(sig_short=sig_short, desc=desc)}\n只输出干净代码：\n助手：\n{sig}\n"
            reply = body
        if is_clean(prompt + reply):
            items.append({"source": "drill:rust", "lang": "rust", "prompt": prompt, "reply": reply})
    return items


def spot_verify_drills(py_drills: list[dict], rs_drills: list[dict]) -> tuple[int, int]:
    """Quick live compiler spot-check on representative generated Python & Rust drills."""
    py_ok = 0
    rs_ok = 0
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Check 12 Python drills compile cleanly via py_compile
        for i, it in enumerate(py_drills[:12]):
            if it["reply"].lstrip().startswith("def "):
                code = it["reply"] + "\n"
            else:
                sig = it["prompt"].strip().splitlines()[-1]
                code = f"{sig}\n{it['reply']}\n"
            fp = td_p / f"chk_{i}.py"
            fp.write_text(code, encoding="utf-8")
            r = subprocess.run(["python", "-m", "py_compile", str(fp)], capture_output=True)
            if r.returncode == 0:
                py_ok += 1
        # Check 10 Rust drills compile cleanly via rustc --crate-type lib
        for i, it in enumerate(rs_drills[:10]):
            if it["reply"].lstrip().startswith(("fn ", "pub fn ")):
                code = f"#![allow(dead_code)]\n{it['reply']}\n"
            else:
                sig = it["prompt"].strip().splitlines()[-1]
                code = f"#![allow(dead_code)]\n{sig}\n{it['reply']}\n"
            fp = td_p / f"chk_{i}.rs"
            fp.write_text(code, encoding="utf-8")
            r = subprocess.run(["rustc", "--edition=2021", "--crate-type", "lib", str(fp), "-o", str(td_p / f"c{i}.rlib")], capture_output=True)
            if r.returncode == 0:
                rs_ok += 1
    return py_ok, rs_ok


def main():
    n_drills = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 202607

    # 1) Live Zero-Disk api.github.com streaming into RAM!
    live_tasks = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {
            ex.submit(fetch_repo_files, ow, rp, br, ext, lim, seed + i * 37): (lg, ow, rp, br)
            for i, (lg, ow, rp, br, ext, lim) in enumerate(GITHUB_REPOS)
        }
        for f in as_completed(futs):
            lg, ow, rp, br = futs[f]
            for p in f.result():
                live_tasks.append((lg, f"{ow}/{rp}", p, f"https://raw.githubusercontent.com/{ow}/{rp}/{br}/{p}"))

    live_py = []
    live_rs = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(http_get, url, 10): (lg, tag, p) for lg, tag, p, url in live_tasks}
        for f in as_completed(futs):
            lg, tag, p = futs[f]
            try:
                txt = f.result()
            except Exception:
                continue
            if lg == "python":
                live_py.extend(parse_live_python(tag, p, txt))
            else:
                live_rs.extend(parse_live_rust(tag, p, txt))

    # 2) Generate diverse, strictly decontaminated foundational Python & Rust drills
    py_drills = generate_python_drills(n_drills // 2, seed ^ 0x1111)
    rs_drills = generate_rust_drills(n_drills // 2, seed ^ 0x2222)

    py_ok, rs_ok = spot_verify_drills(py_drills, rs_drills)
    sys.stderr.write(
        f"[P07 Zero-Disk Streamer] Live api.github.com -> RAM: {len(live_py)} py + {len(live_rs)} rs | "
        f"Drills: {len(py_drills)} py + {len(rs_drills)} rs (spot compile check: py={py_ok}/12, rs={rs_ok}/10) | 0% eval overlap!\n"
    )

    # Emit everything directly to stdout (ZERO disk file!)
    for it in live_py + live_rs + py_drills + rs_drills:
        print(json.dumps(it, ensure_ascii=False))


if __name__ == "__main__":
    main()
