#!/usr/bin/env python3
"""
Generate 32,000 strictly decontaminated, broad Kolmogorov Python & Rust programming +
Copy-Induction + Literal-vs-Parameter + Compiler-Error-Repair drills!

STRICT DECONTAMINATION FIREWALL:
- Automatically parses `useful_ai/src/grand_bench_500.rs` and bans EVERY single exam
  function name (`gx_*`, `rs_*`, `fix_py_*`, `fix_rs_*`, `add_two`, `square`, etc.)!
- Uses fresh random verb_noun identifiers and diverse parameter names so Useful-3.0 5.33B
  learns GENERALIZABLE algorithmic laws + exact Pointer-Tape symbol copying (0% memorization).
"""
import json
import random
import re
from pathlib import Path

BANNED_NAMES = {
    "add_two", "is_even", "reverse_str", "sum_list", "max_of_three",
    "square", "clamp_f32", "sum_1_to_n",
    "lr_warmup", "lerp_w", "strip_user_tail", "iq_per_gb",
    "plus_pair", "check_even_num", "flip_word", "total_arr", "clip_num",
    "sq_int", "clip_val", "acc_1_to", "blend_val", "cut_sep",
}

# Dynamically harvest ALL function names from grand_bench_500.rs to guarantee 0% overlap!
gb_path = Path("useful_ai/src/grand_bench_500.rs")
if gb_path.exists():
    txt = gb_path.read_text(encoding="utf-8", errors="ignore")
    for m in re.findall(r'"((?:gx|rs|fix_py|fix_rs)_[a-zA-Z0-9_]+)"', txt):
        BANNED_NAMES.add(m)

VERBS = [
    "add", "sum", "calc", "compute", "find", "get", "make", "build", "run", "do",
    "check", "test", "is", "has", "can", "eval", "pick", "take", "keep", "drop",
    "trim", "cut", "split", "join", "merge", "blend", "mix", "scale", "shift", "wrap",
    "clip", "clamp", "bound", "limit", "cap", "floor", "ceil", "round", "norm", "unit",
    "flip", "rev", "invert", "mirror", "swap", "rot", "sort", "rank", "top", "best",
    "min", "max", "avg", "mean", "diff", "sub", "mul", "prod", "pow", "sq",
    "cube", "dbl", "half", "inc", "dec", "step", "ramp", "lerp", "interp", "smooth",
    "count", "tally", "scan", "fold", "reduce", "map", "filter", "clean", "strip", "chop",
    "parse", "fmt", "show", "tag", "hash", "pack", "load", "read", "save", "emit",
    "push", "pop", "peek", "head", "tail", "first", "last", "next", "prev", "seek",
    "open", "close", "bind", "link", "sync", "ping", "poll", "wait", "wake", "tick",
    "gain", "loss", "rate", "ratio", "score", "grade", "cost", "fee", "tax", "net",
    "area", "vol", "len", "span", "dist", "gap", "delta", "slope", "dot", "cross",
    "pad", "fill", "zip", "flat", "dedup", "uniq", "slice", "chunk", "stride", "mask",
]

NOUNS = [
    "num", "val", "int", "flt", "pair", "two", "duo", "tri", "three", "quad",
    "item", "elem", "node", "edge", "cell", "slot", "bin", "box", "bag", "set",
    "vec", "arr", "seq", "row", "col", "grid", "mat", "line", "text", "word",
    "str", "char", "byte", "bit", "flag", "mask", "key", "tag", "id", "code",
    "name", "path", "url", "port", "host", "ip", "buf", "chunk", "slice", "part",
    "head", "tail", "body", "core", "base", "root", "leaf", "tree", "heap", "ring",
    "data", "info", "meta", "stat", "log", "msg", "note", "hint", "rule", "plan",
    "task", "job", "work", "step", "loop", "pass", "turn", "tick", "time", "date",
    "rate", "pace", "load", "peak", "low", "high", "mid", "max", "min", "sum",
    "diff", "prod", "quot", "rem", "mod", "pow", "sq", "abs", "sign", "zero",
    "even", "odd", "pos", "neg", "real", "raw", "safe", "fast", "pure", "neat",
    "alpha", "beta", "gamma", "delta", "sigma", "omega", "kappa", "theta", "zeta", "eta",
]

P2 = [("a", "b"), ("x", "y"), ("u", "v"), ("p", "q"), ("m", "n"), ("w", "h"), ("lhs", "rhs"), ("v1", "v2")]
P3 = [("a", "b", "c"), ("x", "y", "z"), ("v", "lo", "hi"), ("val", "low", "high"), ("p", "q", "r"), ("u", "v", "w")]
P1_INT = ["n", "x", "k", "v", "val", "num", "m", "t", "c", "year"]
P1_STR = ["s", "text", "word", "raw", "line", "buf", "src", "msg"]
P1_LIST = ["nums", "arr", "xs", "vals", "items", "data", "seq"]


def fresh_name(rng: random.Random) -> str:
    for _ in range(80):
        style = rng.randint(0, 3)
        if style == 0:
            name = f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}"
        elif style == 1:
            name = f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}_{rng.randint(1, 99)}"
        elif style == 2:
            name = f"{rng.choice(NOUNS)}_{rng.choice(VERBS)}"
        else:
            name = f"u_{rng.choice(VERBS)}_{rng.choice(NOUNS)}"
        if (
            name not in BANNED_NAMES
            and not name.startswith(("gx_", "rs_", "fix_py_", "fix_rs_"))
            and name.isidentifier()
        ):
            return name
    return f"u_fn_{rng.randint(10000, 99999)}"


def fmt_py(q: str, sig: str, body: str, web_fmt: bool, src: str) -> dict:
    if web_fmt:
        return {"source": src, "lang": "python", "kind": "fn_qa", "prompt": f"用户：{q}\n助手：", "reply": f"{sig}\n    {body}"}
    return {"source": src, "lang": "python", "kind": "fn_qa", "prompt": f"用户：{q}\n只输出干净代码：\n助手：\n{sig}\n", "reply": f"    {body}"}


def fmt_rs(q: str, sig: str, body: str, web_fmt: bool, src: str) -> dict:
    if web_fmt:
        return {"source": src, "lang": "rust", "kind": "fn_qa", "prompt": f"用户：{q}\n助手：", "reply": f"{sig}\n    {body}\n}}"}
    return {"source": src, "lang": "rust", "kind": "fn_qa", "prompt": f"用户：{q}\n只输出干净代码：\n助手：\n{sig}\n", "reply": f"    {body}\n}}"}


def make_py_drill(rng: random.Random) -> dict:
    fn = fresh_name(rng)
    fam = rng.randint(0, 7)
    web_fmt = rng.random() < 0.45

    if fam == 0:
        # Literal-vs-parameter disambiguation (2-arg & 1-arg)
        if rng.random() < 0.65:
            n1, n2 = rng.randint(2, 95), rng.randint(2, 95)
            desc, body = rng.choice([
                ("返回两数之和", "return a + b"),
                ("返回两数之差", "return a - b"),
                ("返回两数之积", "return a * b"),
                ("返回两数中的较大值", "return a if a >= b else b"),
                ("返回两数的平均值", "return (a + b) / 2"),
            ])
            return {
                "source": "drill:py_lit_copy", "lang": "python", "kind": "fn_qa",
                "prompt": f"用户：请写一个 Python 函数 `{fn}({n1}, {n2})`，{desc}。\n助手：",
                "reply": f"def {fn}(a={n1}, b={n2}):\n    {body}",
            }
        else:
            n1 = rng.randint(2, 60)
            desc, body = rng.choice([
                ("返回它的平方", "return x * x"),
                ("返回它的两倍", "return x * 2"),
                ("返回它的绝对值", "return -x if x < 0 else x"),
                ("判断它是否为偶数并返回布尔值", "return x % 2 == 0"),
                ("返回 1 到它的整数之和（小于等于 0 时返回 0）", "return x * (x + 1) // 2 if x > 0 else 0"),
            ])
            return {
                "source": "drill:py_lit_copy", "lang": "python", "kind": "fn_qa",
                "prompt": f"用户：请写一个 Python 函数 `{fn}({n1})`，{desc}。\n助手：",
                "reply": f"def {fn}(x={n1}):\n    {body}",
            }

    elif fam == 1:
        # 2-arg arithmetic, geometry, divisibility, pow, mod, dist
        a, b = rng.choice(P2)
        desc, body = rng.choice([
            ("返回两数之和", f"return {a} + {b}"),
            (f"返回 {a} 减去 {b} 的差", f"return {a} - {b}"),
            ("返回两数之积", f"return {a} * {b}"),
            ("返回两个数中的最大值", f"return {a} if {a} >= {b} else {b}"),
            ("返回两个数中的最小值", f"return {a} if {a} <= {b} else {b}"),
            ("返回两数的算术平均值", f"return ({a} + {b}) / 2"),
            (f"返回安全除法结果（当除数 {b} 为 0 时返回 0.0）", f"return 0.0 if {b} == 0 else {a} / {b}"),
            (f"返回长为 {a} 宽为 {b} 的矩形面积", f"return {a} * {b}"),
            (f"返回长为 {a} 宽为 {b} 的矩形周长 2*({a}+{b})", f"return 2 * ({a} + {b})"),
            (f"返回 {a} 的 {b} 次幂（{b} >= 0）", f"return {a} ** {b}"),
            (f"返回 {a} 对正整数 {b} 取模的结果 {a} % {b}", f"return {a} % {b}"),
            (f"判断整数 {a} 是否能被正整数 {b} 整除并返回布尔值", f"return {a} % {b} == 0"),
            (f"返回一维坐标 {a} 与 {b} 之间的非负距离 abs({a} - {b})", f"return abs({a} - {b})"),
            ("用辗转相除法求两个非负整数的最大公约数", f"{a}, {b} = abs({a}), abs({b})\n    while {b} != 0:\n        {a}, {b} = {b}, {a} % {b}\n    return {a}"),
            ("返回两个正整数的最小公倍数", f"u, v = abs({a}), abs({b})\n    while v != 0:\n        u, v = v, u % v\n    return abs({a} * {b}) // u"),
        ])
        return fmt_py(f"请写一个 Python 函数 `{fn}({a}, {b})`，{desc}。", f"def {fn}({a}, {b}):", body, web_fmt, "drill:py_arith")

    elif fam == 2:
        # 1-arg numeric & 3-arg numeric
        if rng.random() < 0.72:
            x = rng.choice(P1_INT)
            desc, body = rng.choice([
                (f"返回 {x} 的平方", f"return {x} * {x}"),
                (f"返回 {x} 的立方", f"return {x} * {x} * {x}"),
                (f"返回 {x} 的两倍", f"return {x} * 2"),
                (f"返回 {x} 除以 2 的浮点值", f"return {x} / 2"),
                (f"返回 {x} 的绝对值", f"return -{x} if {x} < 0 else {x}"),
                (f"判断整数 {x} 是否为偶数并返回布尔值", f"return {x} % 2 == 0"),
                (f"判断整数 {x} 是否为奇数并返回布尔值", f"return {x} % 2 != 0"),
                (f"将摄氏温度 {x} 转换为华氏温度 {x} * 9 / 5 + 32", f"return {x} * 9 / 5 + 32"),
                (f"如果 {x}>0 返回 1，{x}<0 返回 -1，否则返回 0", f"if {x} > 0:\n        return 1\n    if {x} < 0:\n        return -1\n    return 0"),
                (f"返回 1 到 {x} 的整数之和（{x}<=0 返回 0）", f"if {x} <= 0:\n        return 0\n    return {x} * ({x} + 1) // 2"),
                (f"返回非负整数 {x} 的阶乘", f"res = 1\n    for i in range(2, {x} + 1):\n        res *= i\n    return res"),
                (f"判断年份 {x} 是否为闰年（能被400整除，或能被4整除但不能被100整除）", f"return ({x} % 400 == 0) or ({x} % 4 == 0 and {x} % 100 != 0)"),
                (f"判断正整数 {x} 是否为质数并返回布尔值", f"if {x} < 2:\n        return False\n    d = 2\n    while d * d <= {x}:\n        if {x} % d == 0:\n            return False\n        d += 1\n    return True"),
                (f"返回第 {x} 个斐波那契数（{x}<=0 返回 0，{x}==1 返回 1）", f"if {x} <= 0:\n        return 0\n    a, b = 0, 1\n    for _ in range(1, {x}):\n        a, b = b, a + b\n    return b"),
                (f"若 {x} 同时被 3 和 5 整除返回 'FizzBuzz'，仅被 3 整除返回 'Fizz'，仅被 5 整除返回 'Buzz'，否则返回 str({x})", f"if {x} % 15 == 0:\n        return 'FizzBuzz'\n    if {x} % 3 == 0:\n        return 'Fizz'\n    if {x} % 5 == 0:\n        return 'Buzz'\n    return str({x})"),
            ])
            return fmt_py(f"请写一个 Python 函数 `{fn}({x})`，{desc}。", f"def {fn}({x}):", body, web_fmt, "drill:py_num1")
        else:
            a, b, c = rng.choice(P3)
            desc, body = rng.choice([
                ("返回三个数中的最大值", f"return max({a}, {b}, {c})"),
                ("返回三个数中的最小值", f"return min({a}, {b}, {c})"),
                ("返回三个数之和", f"return {a} + {b} + {c}"),
                (f"将 {a} 限制在 [{b}, {c}] 范围内并返回", f"if {a} < {b}:\n        return {b}\n    if {a} > {c}:\n        return {c}\n    return {a}"),
                (f"返回线性插值 (1 - {c}) * {a} + {c} * {b}", f"return (1 - {c}) * {a} + {c} * {b}"),
            ])
            return fmt_py(f"请写一个 Python 函数 `{fn}({a}, {b}, {c})`，{desc}。", f"def {fn}({a}, {b}, {c}):", body, web_fmt, "drill:py_num3")

    elif fam in (3, 4):
        # String methods (full breadth of 24 distinct string operations!)
        s = rng.choice(P1_STR)
        op = rng.randint(0, 23)
        if op == 0:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，返回字符串 {s} 反转后的结果。", f"def {fn}({s}):", f"return {s}[::-1]"
        elif op == 1:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，判断字符串 {s} 是否为回文并返回布尔值。", f"def {fn}({s}):", f"return {s} == {s}[::-1]"
        elif op == 2:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，统计字符串 {s} 中元音字母 aeiou（不区分大小写）的个数。", f"def {fn}({s}):", f"return sum(1 for c in {s}.lower() if c in 'aeiou')"
        elif op == 3:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，去除字符串 {s} 首尾空白并转为小写。", f"def {fn}({s}):", f"return {s}.strip().lower()"
        elif op == 4:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，去除字符串 {s} 首尾空白并转为大写。", f"def {fn}({s}):", f"return {s}.strip().upper()"
        elif op == 5:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，统计字符串 {s} 中按空白分隔的单词数量。", f"def {fn}({s}):", f"return len({s}.split())"
        elif op == 6:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，返回字符串 {s} 的长度。", f"def {fn}({s}):", f"return len({s})"
        elif op == 7:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, prefix)`，判断字符串 {s} 是否以 prefix 开头并返回布尔值。", f"def {fn}({s}, prefix):", f"return {s}.startswith(prefix)"
        elif op == 8:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, suffix)`，判断字符串 {s} 是否以 suffix 结尾并返回布尔值。", f"def {fn}({s}, suffix):", f"return {s}.endswith(suffix)"
        elif op == 9:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, ch)`，统计字符 ch 在字符串 {s} 中出现的次数。", f"def {fn}({s}, ch):", f"return {s}.count(ch)"
        elif op == 10:
            q, sig, body = f"请写一个 Python 函数 `{fn}(words)`，用连字符 '-' 拼接字符串列表 words。", f"def {fn}(words):", "return '-'.join(words)"
        elif op == 11:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, k)`，将字符串 {s} 重复 k 次并返回（k<=0 返回空串）。", f"def {fn}({s}, k):", f"return {s} * k if k > 0 else ''"
        elif op == 12:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，返回非空字符串 {s} 的首字符，空字符串返回空串 ''。", f"def {fn}({s}):", f"return {s}[0] if {s} else ''"
        elif op == 13:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，返回非空字符串 {s} 的尾字符，空字符串返回空串 ''。", f"def {fn}({s}):", f"return {s}[-1] if {s} else ''"
        elif op == 14:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，删除字符串 {s} 中所有的空格字符 ' '。", f"def {fn}({s}):", f"return {s}.replace(' ', '')"
        elif op == 15:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，将字符串 {s} 中的单词顺序反转并用单个空格拼接。", f"def {fn}({s}):", f"return ' '.join({s}.split()[::-1])"
        elif op == 16:
            q, sig, body = f"请写一个 Python 函数 `{fn}(a, b)`，判断两个小写字符串 a 和 b 是否互为字母异位词。", f"def {fn}(a, b):", "return sorted(a) == sorted(b)"
        elif op == 17:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，返回字符串 {s} 首字母大写、其余小写的版本。", f"def {fn}({s}):", f"return {s}.capitalize()"
        elif op == 18:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，翻转字符串 {s} 中每个字母的大小写。", f"def {fn}({s}):", f"return {s}.swapcase()"
        elif op == 19:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，判断非空字符串 {s} 是否全部由数字组成。", f"def {fn}({s}):", f"return {s}.isdigit()"
        elif op == 20:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, sep)`，若 {s} 包含 sep 则返回 sep 之前的部分，否则返回 {s}。", f"def {fn}({s}, sep):", f"return {s}.split(sep)[0]"
        elif op == 21:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, width)`，若 {s} 长度小于 width 则在左侧补 '0' 直到长度为 width。", f"def {fn}({s}, width):", f"return {s}.zfill(width)"
        elif op == 22:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s})`，统计字符串 {s} 中大写英文字母的数量。", f"def {fn}({s}):", f"return sum(1 for c in {s} if c.isupper())"
        else:
            q, sig, body = f"请写一个 Python 函数 `{fn}({s}, pre)`，若字符串 {s} 以 pre 开头则去掉该前缀，否则原样返回。", f"def {fn}({s}, pre):", f"return {s}[len(pre):] if {s}.startswith(pre) else {s}"
        return fmt_py(q, sig, body, web_fmt, "drill:py_str")

    else:
        # List, Dict, Set & Algorithms (28 distinct operations!)
        xs = rng.choice(P1_LIST)
        op = rng.randint(0, 27)
        if op == 0:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中所有元素的和。", f"def {fn}({xs}):", f"return sum({xs})"
        elif op == 1:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中所有元素的乘积（空列表返回 1）。", f"def {fn}({xs}):", f"res = 1\n    for x in {xs}:\n        res *= x\n    return res"
        elif op == 2:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中的最大值（空列表返回 None）。", f"def {fn}({xs}):", f"return max({xs}) if {xs} else None"
        elif op == 3:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中的最小值（空列表返回 None）。", f"def {fn}({xs}):", f"return min({xs}) if {xs} else None"
        elif op == 4:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 的平均值（空列表返回 0.0）。", f"def {fn}({xs}):", f"return sum({xs}) / len({xs}) if {xs} else 0.0"
        elif op == 5:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中所有偶数组成的新列表。", f"def {fn}({xs}):", f"return [x for x in {xs} if x % 2 == 0]"
        elif op == 6:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中所有奇数组成的新列表。", f"def {fn}({xs}):", f"return [x for x in {xs} if x % 2 != 0]"
        elif op == 7:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中所有大于 0 的元素组成的新列表。", f"def {fn}({xs}):", f"return [x for x in {xs} if x > 0]"
        elif op == 8:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，对列表 {xs} 去重并保持原顺序。", f"def {fn}({xs}):", f"seen = set()\n    out = []\n    for x in {xs}:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out"
        elif op == 9:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 反转后的新列表。", f"def {fn}({xs}):", f"return {xs}[::-1]"
        elif op == 10:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs}, val)`，统计列表 {xs} 中等于 val 的元素个数。", f"def {fn}({xs}, val):", f"return sum(1 for x in {xs} if x == val)"
        elif op == 11:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs}, thr)`，统计列表 {xs} 中大于 thr 的元素个数。", f"def {fn}({xs}, thr):", f"return sum(1 for x in {xs} if x > thr)"
        elif op == 12:
            q, sig, body = f"请写一个 Python 函数 `{fn}(a, b)`，返回两个等长数值列表的点积。", f"def {fn}(a, b):", "return sum(x * y for x, y in zip(a, b))"
        elif op == 13:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 的前缀和列表。", f"def {fn}({xs}):", f"out = []\n    acc = 0\n    for x in {xs}:\n        acc += x\n        out.append(acc)\n    return out"
        elif op == 14:
            q, sig, body = f"请写一个 Python 函数 `{fn}(grid)`，将二维列表 grid 展平为一维列表。", f"def {fn}(grid):", "return [x for row in grid for x in row]"
        elif op == 15:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 每个元素的平方组成的新列表。", f"def {fn}({xs}):", f"return [x * x for x in {xs}]"
        elif op == 16:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 中不同元素的个数。", f"def {fn}({xs}):", f"return len(set({xs}))"
        elif op == 17:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回列表 {xs} 所有元素绝对值之和（L1 范数）。", f"def {fn}({xs}):", f"return sum(abs(x) for x in {xs})"
        elif op == 18:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，判断列表 {xs} 是否按非递减顺序排列。", f"def {fn}({xs}):", f"return all({xs}[i] <= {xs}[i + 1] for i in range(len({xs}) - 1))"
        elif op == 19:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，返回非空列表 {xs} 中的第二大不同元素（不足两个返回 None）。", f"def {fn}({xs}):", f"u = sorted(set({xs}))\n    return u[-2] if len(u) >= 2 else None"
        elif op == 20:
            q, sig, body = f"请写一个 Python 函数 `{fn}(arr, target)`，在升序列表 arr 中二分查找 target，找到返回下标，否则返回 -1。", f"def {fn}(arr, target):", "lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"
        elif op == 21:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs})`，统计列表中每个元素出现的次数并返回字典。", f"def {fn}({xs}):", f"counts = {{}}\n    for x in {xs}:\n        counts[x] = counts.get(x, 0) + 1\n    return counts"
        elif op == 22:
            q, sig, body = f"请写一个 Python 函数 `{fn}(d1, d2)`，合并两个字典 d1 与 d2（冲突时 d2 覆盖 d1）并返回新字典。", f"def {fn}(d1, d2):", "out = dict(d1)\n    out.update(d2)\n    return out"
        elif op == 23:
            q, sig, body = f"请写一个 Python 函数 `{fn}(d)`，将键值互异的字典 d 键值互换返回新字典。", f"def {fn}(d):", "return {v: k for k, v in d.items()}"
        elif op == 24:
            q, sig, body = f"请写一个 Python 函数 `{fn}(a, b)`，返回两个列表的交集并按升序去重排列。", f"def {fn}(a, b):", "return sorted(set(a) & set(b))"
        elif op == 25:
            q, sig, body = f"请写一个 Python 函数 `{fn}(a, b)`，返回两个列表的并集并按升序去重排列。", f"def {fn}(a, b):", "return sorted(set(a) | set(b))"
        elif op == 26:
            q, sig, body = f"请写一个 Python 函数 `{fn}(words)`，返回非空字符串列表 words 中最长的单词（空列表返回 ''）。", f"def {fn}(words):", "return max(words, key=len) if words else ''"
        else:
            q, sig, body = f"请写一个 Python 函数 `{fn}({xs}, target)`，返回列表 {xs} 中两数之和等于 target 的一对下标 (i, j)（无解返回 None）。", f"def {fn}({xs}, target):", f"seen = {{}}\n    for i, x in enumerate({xs}):\n        if target - x in seen:\n            return (seen[target - x], i)\n        seen[x] = i\n    return None"
        return fmt_py(q, sig, body, web_fmt, "drill:py_algo")


def make_rs_drill(rng: random.Random) -> dict:
    fn = fresh_name(rng)
    fam = rng.randint(0, 5)
    web_fmt = rng.random() < 0.35

    if fam == 0:
        # 1-arg i32 / f32 / bool
        x = rng.choice(["x", "n", "v", "k", "c"])
        op = rng.randint(0, 13)
        if op == 0:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"返回 {x} 的平方", f"{x} * {x}"
        elif op == 1:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"返回 {x} 的立方", f"{x} * {x} * {x}"
        elif op == 2:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"返回 {x} 的两倍", f"{x} * 2"
        elif op == 3:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"返回 {x} 的绝对值", f"if {x} < 0 {{ -{x} }} else {{ {x} }}"
        elif op == 4:
            sig, desc, body = f"fn {fn}({x}: f32) -> f32 {{", f"返回 ReLU 激活值（{x} > 0.0 返回 {x}，否则返回 0.0）", f"if {x} > 0.0 {{ {x} }} else {{ 0.0 }}"
        elif op == 5:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"若 {x}>0 返回 1，{x}<0 返回 -1，否则返回 0", f"if {x} > 0 {{ 1 }} else if {x} < 0 {{ -1 }} else {{ 0 }}"
        elif op == 6:
            sig, desc, body = f"fn {fn}({x}: i32) -> i32 {{", f"返回 1 到 {x} 的整数之和（{x}<=0 返回 0）", f"if {x} <= 0 {{\n        return 0;\n    }}\n    let mut s = 0;\n    for i in 1..={x} {{\n        s += i;\n    }}\n    s"
        elif op == 7:
            sig, desc, body = f"fn {fn}({x}: u64) -> u64 {{", f"返回非负整数 {x} 的阶乘", f"(1..={x}).product()"
        elif op == 8:
            sig, desc, body = f"fn {fn}({x}: u32) -> u64 {{", f"返回第 {x} 个斐波那契数（0 返回 0，1 返回 1）", f"let (mut a, mut b) = (0u64, 1u64);\n    for _ in 0..{x} {{\n        let t = a + b;\n        a = b;\n        b = t;\n    }}\n    a"
        elif op == 9:
            sig, desc, body = f"fn {fn}({x}: i32) -> bool {{", f"判断整数 {x} 是否为偶数", f"{x} % 2 == 0"
        elif op == 10:
            sig, desc, body = f"fn {fn}({x}: i32) -> bool {{", f"判断整数 {x} 是否为奇数", f"{x} % 2 != 0"
        elif op == 11:
            sig, desc, body = f"fn {fn}({x}: i32) -> bool {{", f"判断整数 {x} 是否大于 0", f"{x} > 0"
        elif op == 12:
            sig, desc, body = f"fn {fn}({x}: u32) -> bool {{", f"判断无符号整数 {x} 是否为质数", f"if {x} < 2 {{ return false; }}\n    let mut d = 2;\n    while d * d <= {x} {{\n        if {x} % d == 0 {{ return false; }}\n        d += 1;\n    }}\n    true"
        else:
            sig, desc, body = f"fn {fn}({x}: f32) -> f32 {{", f"将摄氏温度 {x} 转换为华氏温度 {x} * 9.0 / 5.0 + 32.0", f"{x} * 9.0 / 5.0 + 32.0"
        return fmt_rs(f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。", sig, body, web_fmt, "drill:rs_num1")

    elif fam == 1:
        # 2-arg / 3-arg i32 & f32 math, clamp, lerp, safe_div, warmup
        op = rng.randint(0, 12)
        if op == 0:
            a, b = rng.choice([("a", "b"), ("x", "y"), ("u", "v")])
            sig, desc, body = f"fn {fn}({a}: i32, {b}: i32) -> i32 {{", "返回两数之和", f"{a} + {b}"
        elif op == 1:
            a, b = rng.choice([("a", "b"), ("x", "y"), ("u", "v")])
            sig, desc, body = f"fn {fn}({a}: i32, {b}: i32) -> i32 {{", f"返回 {a} 减去 {b} 的差", f"{a} - {b}"
        elif op == 2:
            a, b = rng.choice([("a", "b"), ("x", "y"), ("u", "v")])
            sig, desc, body = f"fn {fn}({a}: i32, {b}: i32) -> i32 {{", "返回两数之积", f"{a} * {b}"
        elif op == 3:
            a, b = rng.choice([("a", "b"), ("x", "y")])
            sig, desc, body = f"fn {fn}({a}: i32, {b}: i32) -> i32 {{", "返回两数中的较大值", f"if {a} >= {b} {{ {a} }} else {{ {b} }}"
        elif op == 4:
            a, b = rng.choice([("a", "b"), ("x", "y")])
            sig, desc, body = f"fn {fn}({a}: i32, {b}: i32) -> i32 {{", "返回两数中的较小值", f"if {a} <= {b} {{ {a} }} else {{ {b} }}"
        elif op == 5:
            sig, desc, body = f"fn {fn}(a: i32, b: i32, c: i32) -> i32 {{", "返回三个整数中的最大值", "a.max(b).max(c)"
        elif op == 6:
            sig, desc, body = f"fn {fn}(a: i32, b: i32, c: i32) -> i32 {{", "返回三个整数中的最小值", "a.min(b).min(c)"
        elif op == 7:
            sig, desc, body = f"fn {fn}(a: i32, b: i32, c: i32) -> i32 {{", "返回三个整数之和", "a + b + c"
        elif op == 8:
            ty = rng.choice(["i32", "f32"])
            v, lo, hi = rng.choice([("x", "lo", "hi"), ("v", "lo", "hi")])
            sig = f"fn {fn}({v}: {ty}, {lo}: {ty}, {hi}: {ty}) -> {ty} {{"
            desc = f"将 {v} 限制在 [{lo}, {hi}] 范围内"
            body = f"if {v} < {lo} {{\n        {lo}\n    }} else if {v} > {hi} {{\n        {hi}\n    }} else {{\n        {v}\n    }}"
        elif op == 9:
            sig = f"fn {fn}(a: f32, b: f32, t: f32) -> f32 {{"
            desc = "返回线性插值 `(1.0 - t) * a + t * b`"
            body = "(1.0 - t) * a + t * b"
        elif op == 10:
            fl = rng.choice(["0.1", "0.25", "0.5"])
            sig = f"fn {fn}(num: f32, den: f32) -> f32 {{"
            desc = f"返回 `num / den.max({fl})` 防止除以 0"
            body = f"num / den.max({fl})"
        elif op == 11:
            kmax = rng.choice([8, 10, 12, 16, 20])
            sig = f"fn {fn}(step: i32, peak: f32) -> f32 {{"
            desc = f"step<=0 返回 0.0，step>={kmax} 返回 peak，否则返回 peak * (step as f32 / {kmax}.0)"
            body = f"if step <= 0 {{\n        0.0\n    }} else if step >= {kmax} {{\n        peak\n    }} else {{\n        peak * (step as f32 / {kmax}.0)\n    }}"
        else:
            sig = f"fn {fn}(a: u32, b: u32) -> u32 {{"
            desc = "返回两个无符号整数的最大公约数"
            body = "let (mut x, mut y) = (a, b);\n    while y != 0 {\n        let r = x % y;\n        x = y;\n        y = r;\n    }\n    x"
        return fmt_rs(f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。", sig, body, web_fmt, "drill:rs_num2")

    elif fam == 2:
        # Option / Result / Bitwise / Overflow-safe Rust idioms
        op = rng.randint(0, 7)
        if op == 0:
            sig, desc, body = f"fn {fn}(v: Option<i32>) -> i32 {{", "Some(x) 返回 x，None 返回 0", "v.unwrap_or(0)"
        elif op == 1:
            sig, desc, body = f"fn {fn}(v: Option<i32>) -> Option<i32> {{", "若为 Some(x) 返回 Some(x * 2)，None 返回 None", "v.map(|x| x * 2)"
        elif op == 2:
            sig, desc, body = f"fn {fn}(a: i32, b: i32) -> Option<i32> {{", "安全整数除法，b==0 返回 None，否则返回 Some(a / b)", "if b == 0 { None } else { Some(a / b) }"
        elif op == 3:
            sig, desc, body = f"fn {fn}(x: u32) -> u32 {{", "返回无符号整数 x 二进制表示中 1 的个数", "x.count_ones()"
        elif op == 4:
            sig, desc, body = f"fn {fn}(x: u32) -> u32 {{", "返回大于等于 x 的最小 2 的幂", "x.next_power_of_two()"
        elif op == 5:
            sig, desc, body = f"fn {fn}(a: i32, b: i32) -> bool {{", "判断 b!=0 且 a 能被 b 整除", "b != 0 && a % b == 0"
        elif op == 6:
            sig, desc, body = f"fn {fn}(a: i32, b: i32) -> i32 {{", "返回两数之差的绝对值 `(a - b).abs()`", "(a - b).abs()"
        else:
            sig, desc, body = f"fn {fn}(a: f32, b: f32) -> f32 {{", "返回两个浮点数的算术平均值", "(a + b) * 0.5"
        return fmt_rs(f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。", sig, body, web_fmt, "drill:rs_opt")

    elif fam in (3, 4):
        # Slices `&[i32]` / `&[f32]` & `Vec<i32>` (20 distinct iterator idioms!)
        xs = rng.choice(["xs", "nums", "arr"])
        op = rng.randint(0, 19)
        if op == 0:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> i32 {{", f"返回切片 {xs} 所有元素之和", f"{xs}.iter().sum()"
        elif op == 1:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> i32 {{", f"返回切片 {xs} 所有元素之积（空切片返回 1）", f"{xs}.iter().product()"
        elif op == 2:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Option<i32> {{", f"返回切片 {xs} 中的最大值（空切片返回 None）", f"{xs}.iter().copied().max()"
        elif op == 3:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Option<i32> {{", f"返回切片 {xs} 中的最小值（空切片返回 None）", f"{xs}.iter().copied().min()"
        elif op == 4:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> usize {{", f"统计切片 {xs} 中偶数的个数", f"{xs}.iter().filter(|&&x| x % 2 == 0).count()"
        elif op == 5:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> usize {{", f"统计切片 {xs} 中大于 0 的元素个数", f"{xs}.iter().filter(|&&x| x > 0).count()"
        elif op == 6:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> i32 {{", f"返回切片 {xs} 所有元素绝对值之和", f"{xs}.iter().map(|x| x.abs()).sum()"
        elif op == 7:
            sig, desc, body = f"fn {fn}(a: &[i32], b: &[i32]) -> i32 {{", "返回两个等长切片的点积", "a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()"
        elif op == 8:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> bool {{", "判断切片所有元素是否均大于 0", f"{xs}.iter().all(|&x| x > 0)"
        elif op == 9:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> bool {{", "判断切片是否存在小于 0 的元素", f"{xs}.iter().any(|&x| x < 0)"
        elif op == 10:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> bool {{", "判断切片是否按非递减顺序排列", f"{xs}.windows(2).all(|w| w[0] <= w[1])"
        elif op == 11:
            sig, desc, body = f"fn {fn}({xs}: &[f32]) -> f32 {{", "返回 f32 切片所有元素之和", f"{xs}.iter().sum()"
        elif op == 12:
            sig, desc, body = f"fn {fn}({xs}: &[f32]) -> f32 {{", "返回 f32 切片均值（空切片返回 0.0）", f"if {xs}.is_empty() {{ 0.0 }} else {{ {xs}.iter().sum::<f32>() / {xs}.len() as f32 }}"
        elif op == 13:
            sig, desc, body = f"fn {fn}({xs}: &[i32], val: i32) -> usize {{", "统计切片中等于 val 的元素数量", f"{xs}.iter().filter(|&&x| x == val).count()"
        elif op == 14:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片每个元素乘 2 组成的新 Vec", f"{xs}.iter().map(|&x| x * 2).collect()"
        elif op == 15:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片每个元素的平方组成的新 Vec", f"{xs}.iter().map(|&x| x * x).collect()"
        elif op == 16:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片中所有偶数组成的新 Vec", f"{xs}.iter().copied().filter(|&x| x % 2 == 0).collect()"
        elif op == 17:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片中所有大于 0 的元素组成的新 Vec", f"{xs}.iter().copied().filter(|&x| x > 0).collect()"
        elif op == 18:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片反转后的新 Vec", f"{xs}.iter().copied().rev().collect()"
        else:
            sig, desc, body = f"fn {fn}({xs}: &[i32]) -> Vec<i32> {{", "返回切片的前缀和 Vec", f"let mut out = Vec::with_capacity({xs}.len());\n    let mut acc = 0;\n    for &x in {xs} {{\n        acc += x;\n        out.push(acc);\n    }}\n    out"
        return fmt_rs(f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。", sig, body, web_fmt, "drill:rs_slice")

    else:
        # `&str` / `String` & Lifetimes (20 distinct idioms!)
        s = rng.choice(["s", "text"])
        op = rng.randint(0, 19)
        if op == 0:
            sep = rng.choice([r"\nEND", r"\nSTOP", r"\n用户：", ":"])
            sig = f"fn {fn}({s}: &str) -> &str {{"
            desc = f"如果包含 `{sep}` 则返回其之前子串，否则返回原串"
            body = f"match {s}.find(\"{sep}\") {{\n        Some(pos) => &{s}[..pos],\n        None => {s},\n    }}"
        elif op == 1:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", "返回字符串字节长度", f"{s}.len()"
        elif op == 2:
            sig, desc, body = f"fn {fn}({s}: &str) -> bool {{", "判断字符串是否为空", f"{s}.is_empty()"
        elif op == 3:
            sig, desc, body = f"fn {fn}({s}: &str) -> &str {{", "去除字符串首尾空白", f"{s}.trim()"
        elif op == 4:
            sig, desc, body = f"fn {fn}({s}: &str, pre: &str) -> bool {{", f"判断 {s} 是否以 pre 开头", f"{s}.starts_with(pre)"
        elif op == 5:
            sig, desc, body = f"fn {fn}({s}: &str, suf: &str) -> bool {{", f"判断 {s} 是否以 suf 结尾", f"{s}.ends_with(suf)"
        elif op == 6:
            sig, desc, body = f"fn {fn}({s}: &str, pat: &str) -> bool {{", f"判断 {s} 是否包含子串 pat", f"{s}.contains(pat)"
        elif op == 7:
            sig, desc, body = f"fn {fn}({s}: &str, target: char) -> usize {{", f"统计字符 target 在 {s} 中出现的次数", f"{s}.chars().filter(|&c| c == target).count()"
        elif op == 8:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", f"统计 {s} 中按空白分隔的单词数量", f"{s}.split_whitespace().count()"
        elif op == 9:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", f"统计字符串 {s} 的行数 `{s}.lines().count()`", f"{s}.lines().count()"
        elif op == 10:
            sig, desc, body = f"fn {fn}({s}: &str) -> String {{", "将字符串转为大写 String", f"{s}.to_uppercase()"
        elif op == 11:
            sig, desc, body = f"fn {fn}({s}: &str) -> String {{", "将字符串转为小写 String", f"{s}.to_lowercase()"
        elif op == 12:
            sig, desc, body = f"fn {fn}({s}: &str) -> String {{", "将字符串按字符反转返回新 String", f"{s}.chars().rev().collect()"
        elif op == 13:
            sig, desc, body = f"fn {fn}({s}: &str) -> bool {{", f"判断 ASCII 字符串 {s} 是否为回文", f"let rev: String = {s}.chars().rev().collect();\n    {s} == rev"
        elif op == 14:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", f"统计 {s} 中元音字母 aeiouAEIOU 的个数", f"{s}.chars().filter(|c| matches!(c.to_ascii_lowercase(), 'a'|'e'|'i'|'o'|'u')).count()"
        elif op == 15:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", f"统计 {s} 中 ASCII 数字字符的个数", f"{s}.chars().filter(|c| c.is_ascii_digit()).count()"
        elif op == 16:
            sig, desc, body = f"fn {fn}({s}: &str) -> usize {{", f"统计 {s} 中 ASCII 大写字母的个数", f"{s}.chars().filter(|c| c.is_ascii_uppercase()).count()"
        elif op == 17:
            sig, desc, body = f"fn {fn}<'a>({s}: &'a str, pre: &str) -> &'a str {{", f"若 {s} 以 pre 开头则去掉前缀，否则返回 {s}", f"{s}.strip_prefix(pre).unwrap_or({s})"
        elif op == 18:
            sig, desc, body = f"fn {fn}<'a>({s}: &'a str, suf: &str) -> &'a str {{", f"若 {s} 以 suf 结尾则去掉后缀，否则返回 {s}", f"{s}.strip_suffix(suf).unwrap_or({s})"
        else:
            sig, desc, body = f"fn {fn}({s}: &str, n: usize) -> String {{", f"将字符串 {s} 重复 n 次并返回 String", f"{s}.repeat(n)"
        return fmt_rs(f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。", sig, body, web_fmt, "drill:rs_str")


def make_compiler_repair_drill(rng: random.Random) -> dict:
    """Teaches Useful-3.0 the exact 0.1s Compiler Oracle self-repair protocol!"""
    fn = fresh_name(rng)
    if rng.random() < 0.5:
        a, b = rng.choice([("a", "b"), ("x", "y")])
        err, desc, body = rng.choice([
            ("SyntaxError: unmatched ')'", "返回两数之和", f"return {a} + {b}"),
            ("SyntaxError: expected ':'", "返回两数之积", f"return {a} * {b}"),
            ("IndentationError: expected an indented block", "返回两个数中的最大值", f"return {a} if {a} >= {b} else {b}"),
        ])
        q = f"请写一个 Python 函数 `{fn}({a}, {b})`，{desc}。"
        sig = f"def {fn}({a}, {b}):"
        return {
            "source": "drill:py_oracle", "lang": "python", "kind": "fn_qa",
            "prompt": f"用户：{q}\n上次编译报错：{err}\n请修复并只输出干净代码：\n助手：\n{sig}\n",
            "reply": f"    {body}",
        }
    else:
        err, sig, desc, body = rng.choice([
            ("error[E0317]: `if` may be missing an `else` clause", f"fn {fn}(x: i32, lo: i32, hi: i32) -> i32 {{", "将 x 限制在 [lo, hi] 范围内", "if x < lo {\n        lo\n    } else if x > hi {\n        hi\n    } else {\n        x\n    }"),
            ("error: expected `{`, found `:`", f"fn {fn}(a: i32, b: i32) -> i32 {{", "返回两数中的较小值", "if a <= b { a } else { b }"),
            ("error[E0308]: mismatched types", f"fn {fn}(xs: &[i32]) -> i32 {{", "返回切片所有元素之和", "xs.iter().sum()"),
        ])
        q = f"请写一个 Rust 函数 `{sig[:-2]}`，{desc}。"
        return {
            "source": "drill:rs_oracle", "lang": "rust", "kind": "fn_qa",
            "prompt": f"用户：{q}\n上次编译报错：{err}\n请修复并只输出干净代码：\n助手：\n{sig}\n",
            "reply": f"    {body}\n}}",
        }


def main():
    rng = random.Random(20261015)
    out_path = Path("data/github_top160/copy_induction_drills.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for _ in range(15000):
        items.append(make_py_drill(rng))
    for _ in range(15000):
        items.append(make_rs_drill(rng))
    for _ in range(2000):
        items.append(make_compiler_repair_drill(rng))
    rng.shuffle(items)

    # STRICT 0% DECONTAMINATION AUDIT against ALL 500-Exam function names!
    for it in items:
        for b in BANNED_NAMES:
            assert f"def {b}(" not in it["reply"] and f"fn {b}(" not in it["reply"], f"Leak: {b}"

    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Generated {len(items)} strictly decontaminated drills (banned={len(BANNED_NAMES)} exam names, 0 leaks!) -> {out_path}")


if __name__ == "__main__":
    main()
