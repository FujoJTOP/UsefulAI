"""
Fetch real open-source coding books & code directly from GitHub:
  1. Official Python Tutorial & PEP/Intro (github.com/python/cpython Doc/tutorial/*.rst)
  2. Official Rust Programming Language Book (github.com/rust-lang/book src/*.md)
  3. Real GitHub Algorithms (TheAlgorithms/Python & TheAlgorithms/Rust)
Builds clean, strictly eval-decontaminated Code Comprehension + Code Generation JSONL
files in D:/math/data/code_books/ for Useful's Parallel Sub-Learners (Worker-2 & Worker-3).
"""
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path(r"D:\math\data\code_books")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strictly forbidden unseen eval function names -> ZERO contamination guarantee!
FORBIDDEN_EVAL_FNS = {
    "add_two", "is_even", "reverse_str", "sum_list", "max_of_three",
    "square", "clamp_f32", "sum_to_n", "lr_warmup", "lerp_w",
    "strip_user_tail", "iq_per_gb",
}

PYTHON_SOURCES = [
    ("cpython_tutorial_intro", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/introduction.rst"),
    ("cpython_tutorial_controlflow", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/controlflow.rst"),
    ("cpython_tutorial_datastructures", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/datastructures.rst"),
    ("cpython_tutorial_modules", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/modules.rst"),
    ("cpython_tutorial_errors", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/errors.rst"),
    ("cpython_tutorial_classes", "https://raw.githubusercontent.com/python/cpython/main/Doc/tutorial/classes.rst"),
    ("pep8_style_guide", "https://raw.githubusercontent.com/python/peps/main/peps/pep-0008.rst"),
    ("pep20_zen_of_python", "https://raw.githubusercontent.com/python/peps/main/peps/pep-0020.rst"),
    ("gh_algo_py_binary_search", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/searches/binary_search.py"),
    ("gh_algo_py_bubble_sort", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/sorts/bubble_sort.py"),
    ("gh_algo_py_fibonacci", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/dynamic_programming/fibonacci.py"),
    ("gh_algo_py_gcd", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/greatest_common_divisor.py"),
    ("gh_algo_py_prime", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/prime_check.py"),
    ("gh_algo_py_palindrome", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/strings/palindrome.py"),
    ("gh_algo_py_factorial", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/factorial.py"),
    ("gh_algo_py_abs", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/abs.py"),
    ("gh_algo_py_min", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/find_min.py"),
    ("gh_algo_py_max", "https://raw.githubusercontent.com/TheAlgorithms/Python/master/maths/find_max.py"),
]

RUST_SOURCES = [
    ("rust_book_ch03_01_vars", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch03-01-variables-and-mutability.md"),
    ("rust_book_ch03_02_types", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch03-02-data-types.md"),
    ("rust_book_ch03_03_fns", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch03-03-how-functions-work.md"),
    ("rust_book_ch03_05_ctrl", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch03-05-control-flow.md"),
    ("rust_book_ch04_01_own", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch04-01-what-is-ownership.md"),
    ("rust_book_ch04_02_ref", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch04-02-references-and-borrowing.md"),
    ("rust_book_ch04_03_slice", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch04-03-slices.md"),
    ("rust_book_ch05_01_struct", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch05-01-defining-structs.md"),
    ("rust_book_ch06_01_enum", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch06-01-defining-an-enum.md"),
    ("rust_book_ch06_02_match", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch06-02-match.md"),
    ("rust_book_ch06_03_iflet", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch06-03-if-let.md"),
    ("rust_book_ch08_01_vec", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch08-01-vectors.md"),
    ("rust_book_ch08_02_str", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch08-02-strings.md"),
    ("rust_book_ch11_01_tests", "https://raw.githubusercontent.com/rust-lang/book/main/src/ch11-01-writing-tests.md"),
    ("gh_algo_rs_binary_search", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/searching/binary_search.rs"),
    ("gh_algo_rs_gcd", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/math/gcd_of_n_numbers.rs"),
    ("gh_algo_rs_bubble_sort", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/sorting/bubble_sort.rs"),
    ("gh_algo_rs_fibonacci", "https://raw.githubusercontent.com/TheAlgorithms/Rust/master/src/dynamic_programming/fibonacci.rs"),
]


def fetch_url(name: str, url: str) -> tuple[str, str, str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "UsefulAI-SwarmLearner/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
            return (name, url, txt)
    except Exception as e:
        return (name, url, f"__ERR__:{e}")


def is_clean_of_eval(text: str) -> bool:
    low = text.lower()
    for fn in FORBIDDEN_EVAL_FNS:
        if fn in low:
            return False
    return True


def strip_py_docstring(code: str) -> str:
    # Remove triple-quoted docstrings so functions stay concise & clean
    code = re.sub(r'^\s+"""[\s\S]*?"""\n?', "", code, flags=re.MULTILINE)
    code = re.sub(r"^\s+'''[\s\S]*?'''\n?", "", code, flags=re.MULTILINE)
    lines = [l for l in code.splitlines() if l.strip() != ""]
    return "\n".join(lines)


def extract_python_items(name: str, url: str, txt: str) -> list[dict]:
    items = []
    if txt.startswith("__ERR__:"):
        return items

    if url.endswith(".py"):
        lines = txt.splitlines()
        cur_fn = []
        in_fn = False
        for line in lines:
            if line.startswith("def "):
                if cur_fn:
                    code = strip_py_docstring("\n".join(cur_fn))
                    if 2 <= len(code.splitlines()) <= 20 and is_clean_of_eval(code) and "return" in code:
                        items.append(make_py_pair(name, code))
                cur_fn = [line]
                in_fn = True
            elif in_fn:
                if line == "" or line.startswith(" ") or line.startswith("\t"):
                    cur_fn.append(line)
                else:
                    code = strip_py_docstring("\n".join(cur_fn))
                    if 2 <= len(code.splitlines()) <= 20 and is_clean_of_eval(code) and "return" in code:
                        items.append(make_py_pair(name, code))
                    cur_fn = []
                    in_fn = False
        if cur_fn:
            code = strip_py_docstring("\n".join(cur_fn))
            if 2 <= len(code.splitlines()) <= 20 and is_clean_of_eval(code) and "return" in code:
                items.append(make_py_pair(name, code))
    else:
        # Handle PEP 20 Zen of Python directly
        if "pep-0020" in url:
            zen_lines = [l.strip() for l in txt.splitlines() if l.startswith("    ") and len(l.strip()) > 12]
            if zen_lines:
                zen_text = "\n".join(zen_lines[:19])
                items.append({
                    "source": name,
                    "lang": "python",
                    "kind": "book_comprehension",
                    "prompt": "用户：请简述 Python 官方入门守则（PEP 20《Python 之禅》）的核心编程哲学：\n助手：",
                    "reply": f"Python 之禅核心原则：优雅胜于丑陋、明了胜于晦涩、简洁胜于复杂、可读性至关重要。\n{zen_text[:280]}",
                })
        # RST official Python Tutorial & PEP 8: match `.. code-block:: python` AND `...::\n\n` indented blocks!
        pattern = re.compile(
            r"([^\n]{15,240}(?:::|\.\.\s+code-block::\s*python(?:3)?|::\s*))\n\n((?:(?:   |\t)[^\n]*\n|\n)+)",
            re.MULTILINE,
        )
        for m in pattern.finditer(txt):
            header = re.sub(r"`+|:+|\.\.\s+code-block::.*", "", m.group(1)).strip()
            raw_code = m.group(2)
            # Dedent by minimum indentation
            clines = [l for l in raw_code.splitlines() if l.strip()]
            if not clines:
                continue
            min_ind = min(len(l) - len(l.lstrip(" \t")) for l in clines)
            dedented = [l[min_ind:] if len(l) >= min_ind else l for l in raw_code.splitlines()]
            # Clean interactive `>>> ` / `... ` lines while dropping bare output lines unless code
            cleaned_lines = []
            has_prompt = any(l.startswith(">>> ") for l in dedented)
            for l in dedented:
                if has_prompt:
                    if l.startswith(">>> ") or l.startswith("... "):
                        cleaned_lines.append(l[4:])
                else:
                    cleaned_lines.append(l)
            clean_code = "\n".join(cleaned_lines).strip()
            if 14 <= len(clean_code) <= 380 and is_clean_of_eval(clean_code):
                if any(k in clean_code for k in ["def ", "for ", "if ", "return", "class ", "lambda", "[", "="]):
                    items.append({
                        "source": name,
                        "lang": "python",
                        "kind": "book_comprehension",
                        "prompt": f"用户：结合 Python 官方入门守则与教程（{name}），根据要点写出规范的 Python 代码（{header[:85]}）：\n助手：\n",
                        "reply": clean_code[:340],
                    })
                    if len(header) >= 18:
                        items.append({
                            "source": name,
                            "lang": "python",
                            "kind": "code_explain",
                            "prompt": f"用户：请理解并简述下面这段 Python 官方教程代码的作用与规范：\n```python\n{clean_code[:220]}\n```\n助手：",
                            "reply": f"这段来自 Python 官方文档（{name}）的代码展示了核心编程规范：{header[:140]}。",
                        })
    return items[:30]


def make_py_pair(name: str, code: str) -> dict:
    first_line = code.splitlines()[0]
    body = "\n".join(code.splitlines()[1:])[:300]
    return {
        "source": name,
        "lang": "python",
        "kind": "github_fn",
        "prompt": f"用户：参考 GitHub 开源项目 {name}，请实现 Python 函数 `{first_line}`，只输出干净代码：\n助手：\n{first_line}\n",
        "reply": body,
    }


def extract_rust_items(name: str, url: str, txt: str) -> list[dict]:
    items = []
    if txt.startswith("__ERR__:"):
        return items

    if url.endswith(".rs"):
        # Extract clean top-level Rust functions from TheAlgorithms/Rust!
        matches = re.finditer(r"(pub\s+)?fn\s+[a-zA-Z0-9_]+\s*(?:<[^>]*>)?\s*\([^{;]{0,120}\)\s*(?:->[^{;]{0,60})?\{", txt)
        for m in matches:
            start = m.start()
            depth = 0
            end = start
            for pos in range(m.end() - 1, min(len(txt), start + 700)):
                ch = txt[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = pos + 1
                        break
            if end > start:
                fn_code = txt[start:end].strip()
                lines = fn_code.splitlines()
                if 2 <= len(lines) <= 24 and is_clean_of_eval(fn_code) and "unsafe" not in fn_code:
                    sig = lines[0]
                    body = "\n".join(lines[1:])
                    items.append({
                        "source": name,
                        "lang": "rust",
                        "kind": "github_fn",
                        "prompt": f"用户：参考 GitHub 开源项目 {name}，请实现 Rust 函数 `{sig}`，只输出干净函数体：\n助手：\n{sig}\n",
                        "reply": body[:360],
                    })
    else:
        # Official Rust Book Markdown: extract fenced ```rust blocks + adjacent explanatory paragraph!
        pattern = re.compile(r"([^\n]{20,280})\n\n```rust[^\n]*\n(.*?)```", re.DOTALL)
        for m in pattern.finditer(txt):
            para = re.sub(r"<[^>]+>|\[([^\]]+)\]\([^\)]+\)", r"\1", m.group(1)).strip()
            code = m.group(2).strip()
            # Strip mdbook hidden lines `# `
            code_lines = [l for l in code.splitlines() if not l.startswith("# ")]
            code = "\n".join(code_lines).strip()
            if 18 <= len(code) <= 420 and is_clean_of_eval(code) and "unsafe" not in code:
                items.append({
                    "source": name,
                    "lang": "rust",
                    "kind": "book_comprehension",
                    "prompt": f"用户：结合 Rust 官方书籍（{name}），根据说明写出规范的 Rust 代码（要点：{para[:95]}）：\n助手：\n",
                    "reply": code[:360],
                })
                if "fn " in code:
                    items.append({
                        "source": name,
                        "lang": "rust",
                        "kind": "code_explain",
                        "prompt": f"用户：请理解并简述下面这段 Rust 官方书籍代码的核心机制：\n```rust\n{code[:240]}\n```\n助手：",
                        "reply": f"这段 Rust 官方教程（{name}）代码展示了 Rust 类型与内存安全机制：{para[:150]}。",
                    })
    return items[:24]


def main():
    print("Fetching real official Python Docs, Rust Book, and GitHub repositories in parallel...")
    all_jobs = [("py", n, u) for n, u in PYTHON_SOURCES] + [("rs", n, u) for n, u in RUST_SOURCES]
    py_items = []
    rs_items = []
    ok_sources = 0

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_url, n, u): (lang, n, u) for lang, n, u in all_jobs}
        for f in as_completed(futs):
            lang, n, u = futs[f]
            name, url, txt = f.result()
            if txt.startswith("__ERR__:"):
                print(f"  [MISS] {name}: {txt[:80]}")
                continue
            ok_sources += 1
            raw_path = OUT_DIR / "raw" / f"{name}.txt"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(txt, encoding="utf-8")
            if lang == "py":
                got = extract_python_items(name, url, txt)
                py_items.extend(got)
                print(f"  [PY OK] {name:<32} {len(txt):>6} chars -> {len(got):>2} study items")
            else:
                got = extract_rust_items(name, url, txt)
                rs_items.extend(got)
                print(f"  [RS OK] {name:<32} {len(txt):>6} chars -> {len(got):>2} study items")

    # Also include sanitized snippets from Useful's own Rust codebase (strictly excluding meta_bench.rs!)
    own_files = [
        Path(r"D:\math\useful_ai\src\bpe.rs"),
        Path(r"D:\math\useful_ai\src\sandbox.rs"),
    ]
    for of in own_files:
        if of.exists():
            txt = of.read_text(encoding="utf-8", errors="ignore")
            got = extract_rust_items(f"useful_self_{of.stem}", of.name, txt)[:10]
            rs_items.extend(got)
            print(f"  [SELF OK] {of.name:<30} -> {len(got):>2} self-code study items")

    py_out = OUT_DIR / "python_book_corpus.jsonl"
    rs_out = OUT_DIR / "rust_book_corpus.jsonl"
    with py_out.open("w", encoding="utf-8") as f:
        for it in py_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with rs_out.open("w", encoding="utf-8") as f:
        for it in rs_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"\nDONE! Downloaded {ok_sources}/{len(all_jobs)} GitHub/Official Book sources.")
    print(f"  Python Study Corpus: {len(py_items)} items -> {py_out}")
    print(f"  Rust Study Corpus:   {len(rs_items)} items -> {rs_out}")


if __name__ == "__main__":
    main()
