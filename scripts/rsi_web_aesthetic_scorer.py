#!/usr/bin/env python3
"""
Ude Alpha — Objective Web Aesthetic & Engineering Scorer (`rsi_web_aesthetic_scorer.py`)
========================================================================================
Scores standalone HTML5/CSS3/JS pages generated directly by our REAL `SpineCore-52B`
(`52.63B` / `36.00B` active) + `0.97B` anchor on an objective 100-point rubric:
  1. HTML5 Validity & Semantic Landmarks      (20 pts)
  2. Layout Architecture (Grid/Flex/Spacing)  (20 pts)
  3. Color System & Typography Hierarchy      (20 pts)
  4. Visual Polish & Responsive Design        (20 pts)
  5. Interactivity / SVG / Canvas & Cleanliness (20 pts)
  - Hard Garble / Repetition Penalty (-30 pts if degenerate looping detected!)
"""
import argparse
import glob
import json
import os
import re
from collections import Counter
from html.parser import HTMLParser
from typing import Dict, List


class DomAuditor(HTMLParser):
    VOID_TAGS = {"meta", "link", "br", "hr", "img", "input", "source", "path", "circle", "rect", "line", "polygon"}

    def __init__(self):
        super().__init__()
        self.tags: List[str] = []
        self.stack: List[str] = []
        self.unclosed_errors = 0
        self.in_style = False
        self.in_script = False
        self.style_blocks: List[str] = []
        self.script_blocks: List[str] = []
        self.visible_text: List[str] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        self.tags.append(t)
        if t == "style":
            self.in_style = True
        elif t == "script":
            self.in_script = True
        if t not in self.VOID_TAGS:
            self.stack.append(t)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t == "style":
            self.in_style = False
        elif t == "script":
            self.in_script = False
        if t in self.VOID_TAGS:
            return
        if self.stack and self.stack[-1] == t:
            self.stack.pop()
        elif t in self.stack:
            while self.stack and self.stack[-1] != t:
                self.stack.pop()
                self.unclosed_errors += 1
            if self.stack:
                self.stack.pop()
        else:
            self.unclosed_errors += 1

    def handle_data(self, data):
        if self.in_style:
            self.style_blocks.append(data)
        elif self.in_script:
            self.script_blocks.append(data)
        else:
            s = data.strip()
            if s:
                self.visible_text.append(s)


def detect_garble_ratio(text: str) -> float:
    """Measure degenerate 5-word n-gram repetition ratio (0.0 = clean, >0.35 = looping garble)."""
    toks = re.findall(r"[A-Za-z0-9_<>#/:.-]+", text.lower())
    if len(toks) < 25:
        return 0.0
    ngrams = [tuple(toks[i : i + 5]) for i in range(len(toks) - 4)]
    c = Counter(ngrams)
    repeated = sum(v - 1 for v in c.values() if v >= 3)
    return round(repeated / max(1, len(ngrams)), 4)


def score_html_file(path: str) -> dict:
    raw = open(path, encoding="utf-8", errors="replace").read()
    low = raw.lower()
    aud = DomAuditor()
    try:
        aud.feed(raw)
    except Exception:
        aud.unclosed_errors += 5

    tag_set = set(aud.tags)
    css = "\n".join(aud.style_blocks)
    css_l = css.lower()
    js = "\n".join(aud.script_blocks)
    vis = " ".join(aud.visible_text)
    garble_ratio = detect_garble_ratio(raw)
    is_garbled = (garble_ratio > 0.30) or (len(raw.strip()) < 120) or ("<html" not in low and "<div" not in low and "<body" not in low and "<section" not in low)

    # 1. HTML5 Validity & Semantic Landmarks (20 pts)
    p_html = 0.0
    if "<!doctype html>" in low:
        p_html += 3.0
    if "html" in tag_set and "body" in tag_set:
        p_html += 3.0
    if "head" in tag_set and "title" in tag_set:
        p_html += 2.0
    if "meta" in tag_set and "viewport" in low:
        p_html += 2.0
    landmarks = sum(1 for t in ("header", "nav", "main", "section", "article", "footer") if t in tag_set)
    p_html += min(7.0, landmarks * 1.75)
    if aud.unclosed_errors == 0 and len(aud.stack) <= 1 and len(aud.tags) >= 8:
        p_html += 3.0
    elif aud.unclosed_errors <= 2 and len(aud.tags) >= 6:
        p_html += 1.5

    # 2. Layout Architecture (20 pts)
    p_layout = 0.0
    if "display:grid" in css_l.replace(" ", "") or "display: grid" in css_l:
        p_layout += 6.0
    if "display:flex" in css_l.replace(" ", "") or "display: flex" in css_l:
        p_layout += 5.0
    if "grid-template-columns" in css_l or "gap:" in css_l:
        p_layout += 4.0
    if "max-width" in css_l and ("margin:" in css_l or "padding:" in css_l):
        p_layout += 3.0
    if "box-sizing" in css_l or "border-radius" in css_l:
        p_layout += 2.0

    # 3. Color System & Typography Hierarchy (20 pts)
    p_type = 0.0
    if ":root" in css_l and "--" in css_l:
        p_type += 5.0
    colors = set(re.findall(r"#[0-9a-f]{3,8}\b|rgba?\([^)]+\)|hsla?\([^)]+\)", css_l))
    p_type += min(5.0, len(colors) * 1.0)
    if "font-family" in css_l:
        p_type += 3.0
    if "line-height" in css_l or "letter-spacing" in css_l:
        p_type += 3.0
    headings = sum(1 for t in ("h1", "h2", "h3") if t in tag_set)
    p_type += min(4.0, headings * 1.5)

    # 4. Visual Polish & Responsive Design (20 pts)
    p_polish = 0.0
    if "linear-gradient" in css_l or "radial-gradient" in css_l or "backdrop-filter" in css_l:
        p_polish += 5.0
    if "box-shadow" in css_l or "border:" in css_l:
        p_polish += 4.0
    if ":hover" in css_l and "transition" in css_l:
        p_polish += 5.0
    if "@media" in css_l or "clamp(" in css_l or "auto-fit" in css_l:
        p_polish += 4.0
    if "@keyframes" in css_l or "transform:" in css_l:
        p_polish += 2.0

    # 5. Interactivity / SVG / Canvas & Cleanliness (20 pts)
    p_inter = 0.0
    has_svg_canvas = ("svg" in tag_set) or ("canvas" in tag_set)
    if has_svg_canvas:
        p_inter += 6.0
    if len(js.strip()) >= 40:
        p_inter += 4.0
        if "addeventlistener" in js.lower() or "onclick" in low or "requestanimationframe" in js.lower() or "getcontext" in js.lower():
            p_inter += 5.0
        # Brace balance check
        if abs(js.count("{") - js.count("}")) <= 1 and abs(js.count("(") - js.count(")")) <= 1:
            p_inter += 2.0
    if len(vis.split()) >= 25:
        p_inter += 3.0

    raw_total = p_html + p_layout + p_type + p_polish + p_inter
    penalty = 30.0 if garble_ratio > 0.30 else (15.0 if garble_ratio > 0.18 else 0.0)
    total = max(0.0, min(100.0, round(raw_total - penalty, 1)))

    return {
        "file": os.path.basename(path),
        "bytes": len(raw.encode("utf-8")),
        "n_tags": len(aud.tags),
        "n_unique_colors": len(colors),
        "has_css": len(css.strip()) > 30,
        "has_js": len(js.strip()) > 30,
        "has_svg_or_canvas": has_svg_canvas,
        "visible_words": len(vis.split()),
        "unclosed_errors": aud.unclosed_errors,
        "garble_ratio": garble_ratio,
        "is_garbled": is_garbled,
        "subscores": {
            "html5_semantics_20": round(p_html, 1),
            "layout_arch_20": round(p_layout, 1),
            "color_typography_20": round(p_type, 1),
            "polish_responsive_20": round(p_polish, 1),
            "interactivity_clean_20": round(p_inter, 1),
        },
        "penalty": penalty,
        "total_score_100": total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="Glob pattern of HTML files to score")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    files = sorted(glob.glob(args.glob))
    results = [score_html_file(f) for f in files]
    mean_score = round(sum(r["total_score_100"] for r in results) / max(1, len(results)), 2)
    summary = {
        "pattern": args.glob,
        "count": len(results),
        "mean_score_100": mean_score,
        "garbled_count": sum(1 for r in results if r["is_garbled"]),
        "pages": results,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(summary, open(args.out, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
