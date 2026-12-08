#!/usr/bin/env python3
"""Export the editable README overview to PNG, without network access.

    python3 -B scripts/render_readme_diagrams.py
    python3 -B scripts/render_readme_diagrams.py --lang zh-CN --scale 3
    python3 -B scripts/render_readme_diagrams.py --check

Edit docs/assets/diagrams/framework-overview.html, then run this script.
Requires Python 3 and rsvg-convert (macOS: brew install librsvg;
Debian/Ubuntu: apt install librsvg2-bin). No Python packages are required.
Only the selected framework-overview PNG files are written to the repository.
Canvas: 1920 x 1440 (4:3). Default output: 3840 x 2880 pixels.
Temporary files stay outside the repository.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "docs" / "assets" / "diagrams"
SOURCE = DIRECTORY / "framework-overview.html"
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


def localized_svg(language: str) -> tuple[str, int, int]:
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(r'<svg\b[^>]*\bid="overview"[^>]*>.*?</svg>', source, re.S)
    if match is None:
        raise ValueError("The source must contain an inline SVG with id='overview'.")
    root = ET.fromstring(match[0])
    width, height = int(root.attrib["width"]), int(root.attrib["height"])
    if root.attrib["viewBox"] != f"0 0 {width} {height}":
        raise ValueError("SVG viewBox must match its width and height.")
    identifiers: set[str] = set()
    translated = 0
    for node in root.iter():
        identifier = node.get("id")
        if identifier:
            if identifier in identifiers:
                raise ValueError(f"Duplicate SVG id: {identifier}")
            identifiers.add(identifier)
        if "data-en" in node.attrib or "data-zh" in node.attrib:
            if not node.get("data-en") or not node.get("data-zh"):
                raise ValueError("Every localized label needs both English and Chinese text.")
            node.text = node.attrib["data-en" if language == "en" else "data-zh"]
            translated += 1
        if node.tag in {f"{{{NS}}}script", f"{{{NS}}}foreignObject", f"{{{NS}}}image"}:
            raise ValueError("The export SVG must use native, self-contained vector elements.")
    if translated == 0:
        raise ValueError("No bilingual labels found.")
    root.set("lang", language)
    return ET.tostring(root, encoding="unicode"), width, height


def verify_png(path: Path, width: int, height: int) -> None:
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Invalid PNG: {path}")
    if len(header) != 24 or struct.unpack(">II", header[16:24]) != (width, height):
        raise RuntimeError(f"Unexpected image dimensions: {path}")


def render(language: str, scale: int) -> None:
    svg, width, height = localized_svg(language)
    target = DIRECTORY / f"framework-overview.{language}.png"
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise RuntimeError("rsvg-convert was not found. Install librsvg (see --help).")
    with tempfile.TemporaryDirectory(prefix="paimem-overview-") as temporary:
        folder = Path(temporary)
        output = folder / "overview.png"
        result = subprocess.run(
            [rsvg, "--width", str(width * scale), "--height", str(height * scale),
             "--output", str(output)],
            input=svg, text=True, capture_output=True, timeout=45,
        )
        if result.returncode:
            raise RuntimeError("Image export failed:\n" + result.stderr[-2000:])
        verify_png(output, width * scale, height * scale)
        shutil.copyfile(output, target)
    print(f"{target.relative_to(ROOT)} ({width * scale} × {height * scale})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", choices=("en", "zh-CN", "all"), default="all")
    parser.add_argument("--scale", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--check", action="store_true", help="Validate the SVG and translations without writing files")
    arguments = parser.parse_args()
    languages = ("en", "zh-CN") if arguments.lang == "all" else (arguments.lang,)
    for language in languages:
        if arguments.check:
            _, width, height = localized_svg(language)
            print(f"{language}: valid SVG and bilingual labels ({width} × {height})")
        else:
            render(language, arguments.scale)


if __name__ == "__main__":
    main()
