import bz2
import html
import re
import sys
import xml.etree.ElementTree as ET


NS_PREFIXES = (
    "Wikipedia:", "维基百科:", "Help:", "帮助:", "File:", "文件:", "Template:", "模板:",
    "Category:", "分类:", "Portal:", "主题:", "Draft:", "Module:", "模块:", "MediaWiki:",
    "Talk:", "讨论:", "User:", "用户:", "User talk:", "用户讨论:", "Wikipedia talk:",
    "Template talk:", "File talk:", "Category talk:",
)


def local(tag):
    return tag.rsplit("}", 1)[-1]


def clean(text):
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)
    for _ in range(4):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text, flags=re.S)
    text = re.sub(
        r"\[\[(?:File|Image|文件|图像|Category|分类)\s*:[^\]]*\]\]",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\s\]]+\s*([^\]]*)\]", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.M)
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"^[*#:;]+\s*", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 4:
            continue
        cjk = sum(1 for ch in line if "一" <= ch <= "鿿")
        if cjk < 2 and len(line) < 30:
            continue
        if sum(line.count(c) for c in "{}[]<>;=|") > 6:
            continue
        if line.startswith("|") or line.startswith("!"):
            continue
        lines.append(line)

    out = "\n".join(lines)
    out = re.sub(r"\n{2,}", "\n\n", out)
    return out.strip()


def main():
    if len(sys.argv) < 3:
        print("usage: extract_wiki.py <input.xml.bz2> <output.txt> [max_chars]")
        return
    inp, outp = sys.argv[1], sys.argv[2]
    max_chars = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000_000

    total = 0
    pages = 0
    with bz2.open(inp, "rb") as f, open(outp, "w", encoding="utf-8") as g:
        for _event, elem in ET.iterparse(f, events=("end",)):
            if local(elem.tag) != "page":
                continue

            title = ""
            text = ""
            for child in elem:
                if local(child.tag) == "title":
                    title = (child.text or "").strip()
                elif local(child.tag) == "revision":
                    for rc in child:
                        if local(rc.tag) == "text":
                            text = rc.text or ""
            elem.clear()

            if not title or not text:
                continue
            if title.startswith(NS_PREFIXES):
                continue
            lowered = text.lower()
            if "{{disambig" in lowered or "{{disambiguation" in lowered or "{{消歧义" in text:
                continue

            body = clean(text)
            if len(body) < 80:
                continue

            g.write(body)
            g.write("\n\n")
            total += len(body)
            pages += 1

            if pages % 1000 == 0:
                print(f"pages={pages} chars={total}", flush=True)
            if total >= max_chars:
                break

    print(f"done pages={pages} chars={total} out={outp}")
    with open(outp, encoding="utf-8") as f:
        print("sample:", repr(f.read(240)))


if __name__ == "__main__":
    main()
