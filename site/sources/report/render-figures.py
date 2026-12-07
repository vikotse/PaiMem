#!/usr/bin/env python3
"""Export editable HTML/SVG figures and build a single bilingual technical report.

Usage:
    python3 render-figures.py
    python3 render-figures.py --only 04-mempursuit
    python3 render-figures.py --html-only
    python3 render-figures.py --lang en
    python3 render-figures.py --refresh-math --only 04-mempursuit

PNG export requires rsvg-convert (preferred) or Chrome/Edge. Article math and
--refresh-math require pdflatex and pdftocairo. No Python packages or network
access are required. Math uses Latin Modern outlines, embedded as SVG data.
Output PNG width is 2160 px at the default scale of 2.
"""
from __future__ import annotations

import argparse
import base64
import html
import hashlib
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent
SITE_ROOT = ROOT.parents[1]
ARTICLE_OUTPUT = SITE_ROOT / "report" / "index.html"
FIGURES = ROOT / "figures.html"
sys.path.insert(0, str(ROOT.parent))
from site_i18n import merge_locales

# Text roles are shared by every figure. Formula sizes use the same em basis,
# independently of equation width or the presence of fractions/subscripts.
FIGURE_TYPE_SIZES = {
    "title": 42,
    "card-title": 28,
    "body": 24,
    "subtitle": 24,
    "note": 22,
    "eyebrow": 20,
    "value": 28,
    "formula": 28,
    "inline-title": 28,
    "inline-body": 24,
    "inline-note": 22,
}

def validate_figure_typography(svg, figure_id):
    """Check semantic font roles before exporting a figure."""
    root = ET.fromstring(svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    elements = root.findall(".//s:text", ns) + root.findall('.//s:g[@class="tex-math"]', ns)
    for element in elements:
        role = element.get("data-type-role")
        if role not in FIGURE_TYPE_SIZES:
            raise ValueError(f"{figure_id}: missing or unknown text role {role!r}")
        math = element.get("class") == "tex-math"
        actual = float(element.get("data-font-size" if math else "font-size", "0"))
        expected = FIGURE_TYPE_SIZES[role]
        if actual != expected:
            raise ValueError(f"{figure_id}: {role} must be {expected}px, got {actual}px")
        for span in element.findall(".//s:tspan", ns):
            if "font-size" in span.attrib and float(span.get("font-size")) != expected:
                raise ValueError(f"{figure_id}: tspan overrides the {role} type scale")

@lru_cache(maxsize=128)
def latex_svg(source, display=False, color="#182b43"):
    """Compile trusted local TeX into self-contained outlines and baseline metrics."""
    latex = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
    cairo = shutil.which("pdftocairo")
    if not Path(latex).is_file() or not cairo:
        raise RuntimeError("Math rendering requires pdflatex and pdftocairo.")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("Math color must be a six-digit hex value.")
    tex = r"""\documentclass[border=0.3pt]{standalone}
\usepackage{amsmath,amssymb,lmodern,xcolor}
\definecolor{ink}{HTML}{COLOR}
\newsavebox{\mathbox}
\begin{document}%
\sbox{\mathbox}{\color{ink}$STYLE SOURCE$}%
\typeout{PAIMEMDEPTH=\the\dp\mathbox}%
\usebox{\mathbox}%
\end{document}
""".replace("COLOR", color[1:]).replace("STYLE", r"\displaystyle" if display else r"\textstyle").replace("SOURCE", source)
    with tempfile.TemporaryDirectory(prefix="paimem-math-") as directory:
        folder = Path(directory)
        (folder / "math.tex").write_text(tex, encoding="utf-8")
        result = subprocess.run([latex, "-no-shell-escape", "-interaction=nonstopmode",
                                 "-halt-on-error", "-output-directory", directory, "math.tex"],
                                cwd=directory, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError("TeX rendering failed:\n" + result.stdout[-2500:])
        depth = float(re.search(r"PAIMEMDEPTH=([0-9.]+)pt", result.stdout)[1])
        result = subprocess.run([cairo, "-svg", str(folder / "math.pdf"), str(folder / "math.svg")],
                                capture_output=True, text=True, timeout=20)
        if result.returncode:
            raise RuntimeError("PDF-to-SVG conversion failed:\n" + result.stderr)
        svg = (folder / "math.svg").read_text(encoding="utf-8")
    svg = svg[svg.index("<svg"):]
    box = re.search(r'viewBox="([^"]+)"', svg)[1].split()
    width, height = float(box[2]), float(box[3])
    # TeX points are 1/72.27 inch; Cairo emits PDF points (1/72 inch).
    em = 10 * 72 / 72.27
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return uri, width / em, height / em, (depth + 0.3) / 10

def figure_math(source, x, baseline, font_size=28, display=False, color="#182b43", role=None):
    """Editable TeX metadata plus outlined SVG, positioned on a shared baseline."""
    uri, width_em, height_em, depth_em = latex_svg(source, display, color)
    width, height = width_em * font_size, height_em * font_size
    y = baseline - (height_em - depth_em) * font_size
    svg = base64.b64decode(uri.split(",", 1)[1]).decode()
    viewbox = re.search(r'viewBox="([^"]+)"', svg)[1].split()
    contents = svg[svg.index(">") + 1:svg.rindex("</svg>")]
    key = repr((source, float(x), float(baseline), float(font_size), display, color))
    prefix = "tex-" + hashlib.sha256(key.encode()).hexdigest()[:12] + "-"
    for identifier in set(re.findall(r'id="([^"]+)"', contents)):
        contents = contents.replace(f'id="{identifier}"', f'id="{prefix}{identifier}"')
        contents = contents.replace(f'href="#{identifier}"', f'href="#{prefix}{identifier}"')
        contents = contents.replace(f'url(#{identifier})', f'url(#{prefix}{identifier})')
    scale = width / float(viewbox[2])
    role = role or ("formula" if display else {28: "inline-title", 24: "inline-body", 22: "inline-note"}.get(font_size))
    if role not in FIGURE_TYPE_SIZES or font_size != FIGURE_TYPE_SIZES[role]:
        raise ValueError(f"Invalid math type role/size: {role!r}, {font_size}px")
    return (f'<g class="tex-math" data-type-role="{role}" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'data-tex="{html.escape(source, quote=True)}" '
            f'data-baseline="{baseline}" data-font-size="{font_size}" '
            f'data-display="{int(display)}" data-color="{color}" '
            f'data-x="{x}" data-y="{y:.4f}" data-width="{width:.4f}" data-height="{height:.4f}" '
            f'transform="translate({x} {y:.6f}) scale({scale:.9f})" '
            f'aria-label="{html.escape(source, quote=True)}">' + contents + '</g><!-- /tex-math -->')

def refresh_figure_math(figures=FIGURES):
    """Rebuild only the math objects in figures.html from their data-tex values."""
    class Attributes(HTMLParser):
        def handle_starttag(self, tag, attrs):
            if not hasattr(self, "attrs"):
                self.attrs = dict(attrs)
    def replace(match):
        parser = Attributes()
        parser.feed(match[0])
        a = parser.attrs
        return figure_math(a["data-tex"], float(a.get("data-x", a.get("x"))), float(a["data-baseline"]),
                           float(a["data-font-size"]), a["data-display"] == "1", a["data-color"], a.get("data-type-role"))
    pattern = r'<image\b[^>]*class="tex-math"[^>]*/>|<g\b[^>]*class="tex-math"[^>]*>.*?</g><!-- /tex-math -->'
    source, count = re.subn(pattern, replace, figures.read_text(encoding="utf-8"), flags=re.S)
    figures.write_text(source, encoding="utf-8")
    print(f"Refreshed {count} TeX math objects in {figures.name}", flush=True)

def find_browser(explicit=None):
    candidates = [
        explicit,
        os.environ.get("CHROME_BIN"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("microsoft-edge"),
    ]
    for value in candidates:
        if value and Path(value).is_file():
            return value
    raise SystemExit("Chrome or Edge was not found. Pass --browser /path/to/browser.")

def render(browser, figure_id, height, scale, renderer="auto", language="zh"):
    figures = ROOT / ("figures.en.html" if language == "en" else "figures.html")
    target = ROOT / "assets" / language / (figure_id + ".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    source = figures.read_text(encoding="utf-8")
    match = re.search(r'<section class="figure" id="' + re.escape(figure_id) + r'"[^>]*>(<svg.*?</svg>)', source, re.S)
    if not match:
        raise ValueError("Unknown figure: " + figure_id)
    validate_figure_typography(match[1], figure_id)
    rsvg = shutil.which("rsvg-convert")
    if renderer == "rsvg" or (renderer == "auto" and rsvg):
        if not rsvg:
            raise RuntimeError("rsvg-convert was not found.")
        result = subprocess.run([rsvg, "--width", str(1080 * scale), "--height", str(height * scale),
                                 "--output", str(target)], input=match[1], text=True,
                                capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError("SVG export failed:\n" + result.stderr[-2500:])
        verify_png(target, height, scale)
        return
    browser = find_browser(browser)
    with tempfile.TemporaryDirectory(prefix="paimem-render-") as profile:
        args = [
            browser, "--headless", "--disable-gpu", "--hide-scrollbars",
            "--no-first-run", "--no-default-browser-check",
            "--disable-background-networking", "--disable-component-update",
            "--disable-sync", "--disable-extensions",
            "--allow-file-access-from-files",
            "--user-data-dir=" + profile,
            "--force-device-scale-factor=" + str(scale),
            "--window-size=1080," + str(height),
            "--screenshot=" + str(target),
            figures.as_uri() + "?figure=" + figure_id,
        ]
        result = subprocess.run(args, capture_output=True, text=True, timeout=45)
        if result.returncode or not target.exists():
            raise RuntimeError(f"Browser export failed ({result.returncode}):\n" + result.stderr[-2500:])
    verify_png(target, height, scale)

def verify_png(target, height, scale):
    data = target.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("Invalid PNG: " + str(target))
    width, actual_height = struct.unpack(">II", data[16:24])
    expected = (1080 * scale, height * scale)
    if (width, actual_height) != expected:
        raise RuntimeError(f"{target.name}: expected {expected}, got {(width, actual_height)}")
    print(f"Exported {target.name}: {width} × {actual_height}", flush=True)

def article_href(value):
    """Resolve source-relative Markdown links from the generated report directory."""
    parts = urlsplit(value)
    if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
        return value
    relative = Path(os.path.relpath(ROOT / parts.path, ARTICLE_OUTPUT.parent)).as_posix()
    if parts.path.endswith("/"):
        relative += "/"
    return urlunsplit(("", "", relative, parts.query, parts.fragment))

def inline_text(value):
    value = html.escape(value)
    value = re.sub(r"\[([^\]]+)\]\((https?://[^)]+|(?:\./|\.\./|#)[^)]*)\)",
                   lambda m: '<a href="' + html.escape(article_href(html.unescape(m[2])), quote=True) + '">' + m[1] + "</a>",
                   value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
    return value

def inline(value):
    parts = re.split(r"(?<!\\)(\$[^\n$]+(?<!\\)\$)", value)
    rendered = []
    for part in parts:
        if part.startswith("$") and part.endswith("$"):
            source = part[1:-1]
            uri, width, height, depth = latex_svg(source)
            rendered.append(f'<img class="math-inline" src="{uri}" '
                            f'alt="{html.escape(source, quote=True)}" '
                            f'style="width:{width:.4f}em;height:{height:.4f}em;vertical-align:-{depth:.4f}em">')
        else:
            rendered.append(inline_text(part))
    return "".join(rendered)

def math_block(source):
    """The same Latin Modern outlines used in the exported figures."""
    uri, width, height, _ = latex_svg(source, display=True)
    return (f'<div class="equation"><img class="math-display" src="{uri}" '
            f'alt="{html.escape(source, quote=True)}" '
            f'style="width:{width:.4f}em;height:{height:.4f}em"></div>')

def markdown_to_html(source, language="zh"):
    lines = source.splitlines()
    blocks, toc = [], []
    index, section = 0, 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line == "$$":
            equation = []
            index += 1
            while index < len(lines) and lines[index].strip() != "$$":
                equation.append(lines[index])
                index += 1
            blocks.append(math_block("\n".join(equation)))
            index += 1
            continue
        image_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image_match:
            caption, filename = image_match.groups()
            path = ROOT / filename
            if not path.is_file():
                raise RuntimeError("Missing figure: " + str(path))
            encoded = base64.b64encode(path.read_bytes()).decode()
            png_data = path.read_bytes()
            width, height = struct.unpack(">II", png_data[16:24])
            blocks.append('<figure><img src="data:image/png;base64,' + encoded +
                          '" width="' + str(width) + '" height="' + str(height) +
                          '" alt="' + html.escape(caption) + '" loading="lazy" decoding="async" tabindex="0">' +
                          "<figcaption>" + inline(caption) + "</figcaption></figure>")
            index += 1
            continue
        heading = re.match(r"^(#{1,3}) (.+)$", line)
        if heading:
            level, title = len(heading[1]), heading[2]
            if level == 1:
                label = "TECHNICAL REPORT" if language == "en" else "技术报告"
                dek = "Contextual modeling · Complementary evidence · Offline improvement · Deployment" if language == "en" else "上下文建模 · 互补证据选择 · 离线迭代 · 部署取舍"
                blocks.append('<header class="article-header"><p class="eyebrow">PAIMEM · ' + label + '</p><h1>' +
                              inline(title) + '</h1><p class="dek">' + dek + '</p></header>')
            elif level == 2:
                section += 1
                anchor = "section-" + str(section)
                toc.append((anchor, title))
                blocks.append(f'<h2 id="{anchor}">' + inline(title) + "</h2>")
            else:
                blocks.append("<h3>" + inline(title) + "</h3>")
            index += 1
            continue
        if line.startswith("> "):
            quote = []
            while index < len(lines) and lines[index].startswith("> "):
                quote.append(lines[index][2:])
                index += 1
            label = "OVERVIEW" if language == "en" else "导读"
            blocks.append('<aside class="abstract"><span class="abstract-label">' + label + '</span><p>' +
                          inline(" ".join(quote)) + "</p></aside>")
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                row = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in row):
                    rows.append(row)
                index += 1
            header = "<thead><tr>" + "".join("<th scope=\"col\">" + inline(c) + "</th>" for c in rows[0]) + "</tr></thead>"
            body = "<tbody>" + "".join("<tr>" + "".join("<td>" + inline(c) + "</td>" for c in row) + "</tr>" for row in rows[1:]) + "</tbody>"
            blocks.append('<div class="table-wrap"><table>' + header + body + "</table></div>")
            continue
        if re.match(r"^\d+\. ", line):
            items = []
            while index < len(lines) and re.match(r"^\d+\. ", lines[index].strip()):
                items.append(re.sub(r"^\d+\. ", "", lines[index].strip()))
                index += 1
            blocks.append('<ol class="references">' + "".join("<li>" + inline(item) + "</li>" for item in items) + "</ol>")
            continue
        paragraph = [line]
        index += 1
        while index < len(lines) and lines[index].strip():
            if re.match(r"^(#|>|\||!\[|\$\$|\d+\. )", lines[index]):
                break
            paragraph.append(lines[index].strip())
            index += 1
        blocks.append("<p>" + inline(" ".join(paragraph)) + "</p>")
    return "\n".join(blocks), toc

CSS = """
:root{--ink:#28384d;--muted:#62728a;--blue:#245fb8;--line:#dce5ef;--surface:#f3f7fc}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:30px}
body{margin:0;background:#fff;color:var(--ink);font:17px/1.95 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
main{max-width:820px;margin:0 auto;padding:56px 34px 72px}
.article-header{padding-bottom:26px;margin-bottom:28px;border-bottom:1px solid var(--line)}
.eyebrow{font-size:12px;font-weight:700;letter-spacing:.17em;color:var(--blue);margin:0 0 22px}
h1{font-size:36px;line-height:1.55;letter-spacing:-.025em;color:#142c49;margin:0 0 20px;font-weight:750;text-wrap:balance}
.dek{font-size:14px;color:var(--muted);margin:0}
p{margin:20px 0;text-align:justify;overflow-wrap:break-word}
.abstract{padding:24px 28px;background:var(--surface);border-left:3px solid var(--blue);border-radius:0 9px 9px 0;margin:28px 0 36px}
.abstract-label{color:var(--blue);font-size:14px;font-weight:700;letter-spacing:.12em}
.abstract p{font-size:16px;line-height:1.9;margin:10px 0 0}
h2{color:#163f73;font-size:25px;line-height:1.5;margin:56px 0 24px;padding:0 0 0 15px;border-left:4px solid #3978c9;scroll-margin-top:25px}
h3{font-size:20px;color:#213e62;line-height:1.65;margin:32px 0 14px;font-weight:650}
a{color:var(--blue);text-decoration:none;border-bottom:1px solid #bccfe5}
a:hover{color:#133b72;border-color:#133b72}
figure{margin:32px 0 30px;padding:12px 12px 0;border:1px solid var(--line);border-radius:10px;background:#fff;overflow:hidden}
figure img{display:block;width:100%;height:auto;cursor:zoom-in}
figcaption{color:var(--muted);font-size:13px;line-height:1.7;text-align:center;padding:15px 8px 17px;border-top:1px solid #edf1f6;margin-top:10px}
.table-wrap{overflow-x:auto;margin:27px 0;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums;text-align:left}
th,td{padding:13px 16px;border-bottom:1px solid #e6edf4;white-space:nowrap}
th{background:var(--surface);font-weight:650;color:#274365}
td:not(:first-child),th:not(:first-child){text-align:right}
tbody tr:last-child td{border-bottom:0}
tbody tr:nth-child(even){background:#fafcfe}
.equation{margin:28px 0;padding:25px 10px;background:#f7f9fc;border:1px solid #e6edf5;border-radius:7px;overflow-x:auto;font-size:21px}
.math-inline{display:inline-block;max-width:none}
.math-display{display:block;margin:0 auto;max-width:none}
.references{font-size:14px;line-height:1.9;color:var(--muted);padding-left:22px}
.references li{padding:5px 0;overflow-wrap:anywhere}
.toc{position:fixed;left:max(22px,calc(50vw - 660px));top:56px;width:210px;font-size:12px;line-height:1.65}
.toc summary{font-weight:700;color:#344f70;cursor:pointer;padding-bottom:10px}
.toc a{display:block;padding:7px 0;border:0;color:var(--muted)}
.toc a:hover{color:var(--blue)}
.footer{border-top:1px solid var(--line);padding-top:24px;margin-top:44px;font-size:12px;color:var(--muted)}
dialog{border:0;border-radius:12px;padding:14px;background:#fff;max-width:min(96vw,1120px);max-height:95vh;overflow:auto}
dialog::backdrop{background:rgba(17,31,49,.78)}
dialog img{display:block;max-width:100%;height:auto}
dialog button{position:sticky;top:0;float:right;border:1px solid #ccd6e5;border-radius:30px;background:#fff;color:#203a59;font-size:14px;padding:8px 16px;cursor:pointer}
:focus-visible{outline:3px solid #75a4e3;outline-offset:3px}
@media(max-width:1280px){.toc{position:static;width:auto;max-width:752px;margin:0 auto;padding:22px 0 0;border-bottom:1px solid var(--line)}.toc nav{display:grid;grid-template-columns:1fr 1fr;column-gap:20px;padding-bottom:15px}.toc a{font-size:13px}main{padding-top:30px}}
@media(max-width:820px){.toc{margin:0 25px}}
@media(max-width:600px){body{font-size:16px;line-height:1.9}main{padding:28px 22px 48px}h1{font-size:28px;line-height:1.5}.article-header{padding-bottom:22px}.eyebrow{margin-bottom:16px}.dek{font-size:12px}.abstract{padding:19px 19px;margin:24px 0 32px}.abstract p{font-size:15px}h2{font-size:22px;margin:43px 0 22px;padding-left:11px}h3{font-size:18px;margin:28px 0 13px}p{margin:18px 0}figure{margin:26px -10px;padding:4px 4px 0;border-radius:6px}figcaption{font-size:12px;padding:10px 8px 12px;margin-top:3px}.equation{font-size:16px;padding:22px 8px}.table-wrap{margin:22px -4px}th,td{padding:10px 11px;font-size:13px}.toc{margin:0 22px;padding-top:17px}.toc nav{display:block}.toc a{padding:6px 0}}
@media print{.toc,dialog{display:none}main{max-width:none;margin:0;padding:0}body{font-size:11pt;color:#111}h1{font-size:23pt}h2{font-size:17pt;margin-top:25pt;break-after:avoid}h3{break-after:avoid}figure{break-inside:avoid;max-width:550px;margin:18px auto}a{color:inherit;border:0}.equation,.table-wrap{break-inside:avoid}}
"""

def article_document(language="zh"):
    english = language == "en"
    suffix = ".en" if english else ""
    source = (ROOT / ("article" + suffix + ".md")).read_text(encoding="utf-8")
    content, toc = markdown_to_html(source, language)
    title = source.splitlines()[0].lstrip("# ")
    home = "../index.html"
    labels = {
        "skip": "Skip to content" if english else "跳转到正文",
        "home": "PaiMem home" if english else "PaiMem 首页",
        "menu": "Menu" if english else "菜单",
        "nav": "Main navigation" if english else "主导航",
        "approach": "Approach" if english else "核心方法",
        "results": "Evaluation" if english else "评测结果",
        "report": "Technical report" if english else "技术报告",
        "github": "GitHub repository (opens in a new tab)" if english else "GitHub 仓库（新标签页打开）",
        "toc": "Contents" if english else "文章目录",
        "back": "← Back to the project" if english else "← 返回项目首页",
        "top": "Back to top ↑" if english else "回到文章开头 ↑",
        "footer": "PaiMem technical report · Select a figure to enlarge" if english else "PaiMem 技术报告 · 点击配图可放大查看",
        "preview": "Figure preview" if english else "配图预览",
        "close": "Close ×" if english else "关闭 ×",
        "close_label": "Close figure preview" if english else "关闭配图预览",
        "description": "PaiMem technical report: memory retrieval, Small-to-Big contextual modeling, MemPursuit, offline Harness RSI, and evaluation." if english else "PaiMem 技术报告：长期记忆读取、Small-to-Big 上下文建模、MemPursuit 互补证据选择、Harness RSI 离线迭代与评测分析。",
    }
    lang = "en" if english else "zh-CN"
    head = f"""<meta name="description" content="{labels['description']}">
<link rel="canonical" href="https://vikotse.github.io/PaiMem/report/">
<link rel="alternate" hreflang="zh-CN" href="./?lang=zh">
<link rel="alternate" hreflang="en" href="./?lang=en">
<link rel="alternate" hreflang="x-default" href="./">
<script src="../assets/language.js"></script>
<script src="../assets/site.js" defer></script>"""
    zh_current = '' if english else ' aria-current="true"'
    en_current = ' aria-current="true"' if english else ''
    header = f"""<a class="site-skip" href="#main">{labels['skip']}</a>
<header class="site-header"><div class="site-nav-wrap">
<a class="site-brand" href="{home}" aria-label="{labels['home']}"><span>PaiMem</span></a>
<div class="site-controls"><div class="site-languages" role="group" aria-label="语言 / Language"><a href="./?lang=zh" data-language="zh" lang="zh-CN" hreflang="zh-CN"{zh_current}>中文</a><span aria-hidden="true">/</span><a href="./?lang=en" data-language="en" lang="en" hreflang="en"{en_current}>EN</a></div>
<button class="site-menu-toggle" type="button" aria-expanded="false" aria-controls="site-nav" hidden>{labels['menu']} <span aria-hidden="true">☰</span></button></div>
<nav class="site-nav" id="site-nav" aria-label="{labels['nav']}"><a href="{home}#approach">{labels['approach']}</a><a href="{home}#rsi">Harness RSI</a><a href="{home}#results">{labels['results']}</a><a href="#main" aria-current="page">{labels['report']}</a><a class="site-nav-github" href="https://github.com/vikotse/PaiMem" target="_blank" rel="noopener noreferrer" aria-label="{labels['github']}"><svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 .8a11.2 11.2 0 0 0-3.54 21.83c.56.1.77-.24.77-.54v-2.1c-3.13.68-3.79-1.33-3.79-1.33-.51-1.3-1.25-1.65-1.25-1.65-1.02-.7.08-.69.08-.69 1.13.08 1.73 1.16 1.73 1.16 1 1.72 2.63 1.22 3.27.93.1-.73.39-1.22.71-1.5-2.5-.28-5.12-1.25-5.12-5.57 0-1.23.44-2.23 1.15-3.02-.12-.29-.5-1.43.11-2.98 0 0 .94-.3 3.08 1.15A10.7 10.7 0 0 1 12 6.11c.95 0 1.9.13 2.8.38 2.14-1.45 3.08-1.15 3.08-1.15.61 1.55.23 2.69.11 2.98.72.79 1.15 1.79 1.15 3.02 0 4.33-2.63 5.29-5.14 5.57.4.35.76 1.03.76 2.08v3.1c0 .3.2.65.78.54A11.2 11.2 0 0 0 12 .8Z"></path></svg>GitHub <span aria-hidden="true">↗</span></a></nav>
</div></header>"""
    toc_links = "".join('<a href="#' + anchor + '">' + html.escape(label) + "</a>" for anchor, label in toc)
    doc = f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>' + html.escape(title) + '</title>' + head + '<style>' + CSS + '</style><link rel="stylesheet" href="../assets/site.css"></head><body class="article-page">' + header
    # Load shared CSS after report styles so navigation and language-specific layout take precedence.
    doc += '<details class="toc" open><summary>' + labels['toc'] + '</summary><nav aria-label="' + labels['toc'] + '">' + toc_links + "</nav></details>"
    doc += '<main id="main"><a class="article-back" href="' + home + '">' + labels['back'] + '</a><article>' + content + '</article><footer class="footer">' + labels['footer'] + '<br><a href="' + home + '">' + labels['back'] + '</a> · <a href="#main">' + labels['top'] + '</a></footer></main>'
    doc += '<dialog aria-label="' + labels['preview'] + '"><button type="button" aria-label="' + labels['close_label'] + '">' + labels['close'] + '</button><img alt=""></dialog>'
    doc += """<script>
const dialog=document.querySelector("dialog"), preview=dialog.querySelector("img");
let activeFigure;
function showFigure(img){activeFigure=img;preview.src=img.src;preview.alt=img.alt;dialog.showModal();}
document.addEventListener("paimem:languagechange",()=>{if(dialog.open&&activeFigure){preview.src=activeFigure.src;preview.alt=activeFigure.alt;}});
document.querySelectorAll("figure img").forEach(img=>{
 img.addEventListener("click",()=>showFigure(img));
 img.addEventListener("keydown",event=>{if(event.key==="Enter"||event.key===" "){event.preventDefault();showFigure(img);}});
});
dialog.querySelector("button").addEventListener("click",()=>dialog.close());
dialog.addEventListener("click",event=>{if(event.target===dialog)dialog.close();});
if(matchMedia("(max-width: 1280px)").matches)document.querySelector(".toc").open=false;
</script></body></html>"""
    return doc


def build_article():
    doc = merge_locales(article_document("zh"), article_document("en"))
    output = ARTICLE_OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(doc, encoding="utf-8")
    print(f"Built {output.relative_to(SITE_ROOT)}: in-place zh/en switching, localized figures, LaTeX/SVG math", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="Chrome or Edge executable")
    parser.add_argument("--renderer", choices=["auto", "rsvg", "chromium"], default="auto",
                        help="auto prefers rsvg-convert for the embedded SVG figures")
    parser.add_argument("--only", help="Figure ID, such as 04-mempursuit")
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--lang", choices=["zh", "en", "all"], default="all",
                        help="Figure language to refresh; the report always includes both languages")
    parser.add_argument("--refresh-math", action="store_true", help="Rebuild embedded TeX math")
    parser.add_argument("--scale", type=int, default=2, choices=[1, 2, 3])
    args = parser.parse_args()
    languages = ["zh", "en"] if args.lang == "all" else [args.lang]
    for language in languages:
        figures = ROOT / ("figures.en.html" if language == "en" else "figures.html")
        assets = ROOT / "assets" / language
        entries = re.findall(r'<section class="figure" id="([^"]+)" data-height="(\d+)"', figures.read_text(encoding="utf-8"))
        if args.only and args.only not in {key for key, _ in entries}:
            parser.error("Unknown figure ID: " + args.only)
        if args.refresh_math:
            refresh_figure_math(figures)
        if not args.html_only:
            for figure_id, height in entries:
                if not args.only or args.only == figure_id:
                    render(args.browser, figure_id, int(height), args.scale, args.renderer, language)
        if not entries or not all((assets / (key + ".png")).exists() for key, _ in entries):
            raise SystemExit(f"Missing figures for {language}; export all six PNGs before building the report.")
    build_article()

if __name__ == "__main__":
    main()
