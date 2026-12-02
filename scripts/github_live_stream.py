"""
Zero-Disk Live GitHub Code Streamer (`api.github.com` + `raw.githubusercontent.com` -> stdout RAM pipe).
Writes ZERO files to disk! Discovers repository file trees via `api.github.com/repos/.../git/trees/HEAD?recursive=1`,
reads raw Python/Rust source directly into memory, enforces safety + eval-decontamination filters,
and emits clean JSONL study items directly to stdout for Useful's <3GB SharedSwarm sub-learners.
"""
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.stdout.reconfigure(encoding="utf-8")

FORBIDDEN_EVAL_FNS = {
    "add_two", "is_even", "reverse_str", "sum_list", "max_of_three",
    "square", "clamp_f32", "sum_to_n", "lr_warmup", "lerp_w",
    "strip_user_tail", "iq_per_gb",
}
BANNED_APIS = ("import os", "subprocess", "eval(", "exec(", "open(", "std::process", "std::fs", "std::net", "unsafe ")

REPOS = [
    ("python", "TheAlgorithms", "Python", "master", ".py"),
    ("rust", "TheAlgorithms", "Rust", "master", ".rs"),
    ("rust", "rust-lang", "book", "main", ".md"),
    ("python", "python", "cpython", "main", ".rst"),
]

HEADERS = {"User-Agent": "UsefulAI-ZeroDisk-GitHub-Streamer/1.0"}
if os.environ.get("GITHUB_TOKEN"):
    HEADERS["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"


def http_get(url: str, timeout: int = 10) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def is_safe_and_clean(code: str) -> bool:
    low = code.lower()
    if any(fn in low for fn in FORBIDDEN_EVAL_FNS):
        return False
    if any(bad in low for bad in BANNED_APIS):
        return False
    return True


def fetch_repo_paths_via_api(owner: str, repo: str, branch: str, ext: str, seed: int) -> list[str]:
    api_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
    try:
        data = json.loads(http_get(api_url, timeout=10))
        tree = data.get("tree", [])
        paths = []
        for node in tree:
            if node.get("type") != "blob":
                continue
            p = node.get("path", "")
            sz = node.get("size", 0)
            if not p.endswith(ext) or sz < 250 or sz > 28000:
                continue
            if repo == "cpython" and not p.startswith("Doc/tutorial/"):
                continue
            if repo == "book" and not p.startswith("src/ch"):
                continue
            if "__init__" in p or "test" in p.lower():
                continue
            paths.append(p)
        rng = random.Random(seed)
        rng.shuffle(paths)
        return paths[:6]
    except Exception:
        return []


def parse_py_source(repo_tag: str, path: str, txt: str) -> list[dict]:
    items = []
    if path.endswith(".rst"):
        pat = re.compile(r"([^\n]{15,200}::)\n\n((?:(?:   |\t)[^\n]*\n|\n)+)", re.MULTILINE)
        for m in pat.finditer(txt):
            hdr = m.group(1).replace("::", "").strip()
            lines = [l.lstrip() for l in m.group(2).splitlines() if l.strip()]
            code = "\n".join(re.sub(r"^(>>> |\.\.\. )", "", l) for l in lines if l.startswith((">>> ", "... ")) or "def " in l or "return" in l)
            if 18 <= len(code) <= 300 and is_safe_and_clean(code):
                items.append({
                    "source": f"api.github:{repo_tag}/{path}",
                    "lang": "python",
                    "kind": "live_github_doc",
                    "prompt": f"用户：阅读 GitHub Python 官方文档（{path}），写出规范示例（{hdr[:75]}）：\n助手：\n",
                    "reply": code[:280],
                })
        return items[:3]

    # Clean Python function extraction from live GitHub .py file
    txt = re.sub(r'^\s+"""[\s\S]*?"""\n?', "", txt, flags=re.MULTILINE)
    txt = re.sub(r"^\s+'''[\s\S]*?'''\n?", "", txt, flags=re.MULTILINE)
    cur = []
    in_fn = False
    for line in txt.splitlines():
        if line.startswith("def "):
            if cur and 2 <= len(cur) <= 16:
                code = "\n".join(cur).strip()
                if "return" in code and is_safe_and_clean(code):
                    sig = cur[0]
                    body = "\n".join(cur[1:])
                    items.append({
                        "source": f"api.github:{repo_tag}/{path}",
                        "lang": "python",
                        "kind": "live_github_code",
                        "prompt": f"用户：直读 GitHub 源码 `{repo_tag}/{path}`，写出 Python 函数 `{sig}`：\n助手：\n{sig}\n",
                        "reply": body[:280],
                    })
            cur = [line]
            in_fn = True
        elif in_fn:
            if line == "" or line.startswith((" ", "\t")):
                if line.strip():
                    cur.append(line)
            else:
                in_fn = False
    return items[:3]


def parse_rs_source(repo_tag: str, path: str, txt: str) -> list[dict]:
    items = []
    if path.endswith(".md"):
        pat = re.compile(r"([^\n]{20,220})\n\n```rust[^\n]*\n(.*?)```", re.DOTALL)
        for m in pat.finditer(txt):
            para = re.sub(r"<[^>]+>|\[([^\]]+)\]\([^\)]+\)", r"\1", m.group(1)).strip()
            code = "\n".join(l for l in m.group(2).splitlines() if not l.startswith("# ")).strip()
            if 18 <= len(code) <= 320 and is_safe_and_clean(code):
                items.append({
                    "source": f"api.github:{repo_tag}/{path}",
                    "lang": "rust",
                    "kind": "live_github_book",
                    "prompt": f"用户：直读 GitHub Rust 官方书籍（{path}），写出规范 Rust 代码（{para[:75]}）：\n助手：\n",
                    "reply": code[:300],
                })
        return items[:3]

    for m in re.finditer(r"(pub\s+)?fn\s+[a-zA-Z0-9_]+\s*(?:<[^>]*>)?\s*\([^{;]{0,100}\)\s*(?:->[^{;]{0,50})?\{", txt):
        start = m.start()
        depth = 0
        end = start
        for pos in range(m.end() - 1, min(len(txt), start + 520)):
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
            if 2 <= len(lines) <= 18 and is_safe_and_clean(fn_code):
                sig = lines[0]
                body = "\n".join(lines[1:])
                items.append({
                    "source": f"api.github:{repo_tag}/{path}",
                    "lang": "rust",
                    "kind": "live_github_code",
                    "prompt": f"用户：直读 GitHub 源码 `{repo_tag}/{path}`，写出 Rust 函数 `{sig}`：\n助手：\n{sig}\n",
                    "reply": body[:300],
                })
    return items[:3]


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    tasks = []
    # 1) Query api.github.com trees in parallel (only 4 API calls total -> zero disk!)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_repo_paths_via_api, ow, rp, br, ext, seed + i * 31): (lg, ow, rp, br) for i, (lg, ow, rp, br, ext) in enumerate(REPOS)}
        for f in as_completed(futs):
            lg, ow, rp, br = futs[f]
            for p in f.result():
                raw_url = f"https://raw.githubusercontent.com/{ow}/{rp}/{br}/{p}"
                tasks.append((lg, f"{ow}/{rp}", p, raw_url))

    # 2) Stream selected source files directly into RAM (zero disk write!) and emit JSONL on stdout
    emitted = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(http_get, url, 10): (lg, tag, p) for lg, tag, p, url in tasks}
        for f in as_completed(futs):
            lg, tag, p = futs[f]
            try:
                txt = f.result()
            except Exception:
                continue
            items = parse_py_source(tag, p, txt) if lg == "python" else parse_rs_source(tag, p, txt)
            for it in items:
                print(json.dumps(it, ensure_ascii=False))
                emitted += 1
    sys.stderr.write(f"[github_live_stream] Zero-disk streamed {emitted} live items from api.github.com -> RAM!\n")


if __name__ == "__main__":
    main()
