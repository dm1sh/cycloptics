"""Render the test pages the runtime smoke test runs on.

Adapted from john-rocky/hf-to-litertlm `paddleocr_work/make_test_docs.py`
(Apache-2.0). Synthetic pages with known text, so the smoke test can assert on
content instead of merely checking that something was printed. Dark text on
white, no antialiasing tricks, a real ruled table, and a display formula.

    python conversion/make_test_docs.py <out_dir>
"""

from __future__ import annotations

import argparse
import glob
import os

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False):
    want = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True):
        if path.endswith(want):
            return ImageFont.truetype(path, size)
    for path in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def para(path: str) -> None:
    im = Image.new("RGB", (960, 540), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 36), "Quarterly Report 2026", font=_font(34, True), fill="black")
    lines = [
        "Revenue increased by 18.4% to $2,315 million in Q2 2026,",
        "driven by strong demand for on-device AI accelerators.",
        "Operating margin improved from 21.3% to 24.7%, while R&D",
        "spending reached $412 million, up 9% year over year.",
        "The board approved a dividend of $0.85 per share, payable",
        "on August 15, 2026 to shareholders of record.",
    ]
    for i, line in enumerate(lines):
        d.text((40, 110 + i * 40), line, font=_font(24), fill="black")
    d.text((40, 400), "Contact: ir@example.com | +1 (555) 010-2345", font=_font(22), fill="black")
    im.save(path)


def table(path: str) -> None:
    im = Image.new("RGB", (900, 420), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 26), "Table 1: model profiles", font=_font(26, True), fill="black")
    rows = [
        ["Profile", "Size", "Backend"],
        ["fp16", "1.39 GB", "GPU"],
        ["int8", "1.04 GB", "CPU"],
        ["layout", "130 MB", "CPU"],
    ]
    x0, y0, widths, rh = 40, 90, [280, 240, 240], 64
    for r, row in enumerate(rows):
        x = x0
        for c, cell in enumerate(row):
            d.rectangle([x, y0 + r * rh, x + widths[c], y0 + (r + 1) * rh], outline="black", width=2)
            d.text((x + 14, y0 + r * rh + 18), cell, font=_font(24, r == 0), fill="black")
            x += widths[c]
    im.save(path)


def formula(path: str) -> None:
    im = Image.new("RGB", (760, 260), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 40), "For a right triangle with legs a and b:", font=_font(24), fill="black")
    d.text((150, 120), "a2 + b2 = c2", font=_font(40), fill="black")
    im.save(path)


def page(path: str) -> None:
    """A whole page with several region kinds, for the layout + OCR combination."""
    im = Image.new("RGB", (1000, 1400), "white")
    d = ImageDraw.Draw(im)
    d.text((60, 50), "Quarterly Report", font=_font(44, True), fill="black")
    d.text((60, 130), "1. Introduction", font=_font(28, True), fill="black")
    for i, line in enumerate(
        [
            "Cycloptics reads a page in two stages. The layout model",
            "finds regions and their reading order, then a small",
            "vision-language model transcribes each region.",
            "Tables become Markdown and formulas become LaTeX.",
        ]
    ):
        d.text((60, 190 + i * 38), line, font=_font(24), fill="black")
    x0, y0, widths, rh = 60, 380, [220, 160, 160], 46
    for r, row in enumerate([["Model", "Size", "Backend"], ["fp16", "1.39 GB", "GPU"], ["int8", "1.04 GB", "CPU"]]):
        x = x0
        for c, cell in enumerate(row):
            d.rectangle([x, y0 + r * rh, x + widths[c], y0 + (r + 1) * rh], outline="black", width=2)
            d.text((x + 10, y0 + r * rh + 10), cell, font=_font(22), fill="black")
            x += widths[c]
    d.text((60, 560), "Table 1: model profiles", font=_font(20), fill="black")
    d.text((60, 640), "2. Method", font=_font(28, True), fill="black")
    d.text((60, 700), "The energy relation is E = mc2 for a body at rest.", font=_font(24), fill="black")
    d.text((300, 770), "a2 + b2 = c2", font=_font(30), fill="black")
    for i, line in enumerate(
        [
            "Reading order matters on multi-column pages.",
            "A single global relation can jump between columns.",
            "Dual relations keep the flow inside a block.",
        ]
    ):
        d.text((60, 860 + i * 38), line, font=_font(24), fill="black")
    d.rectangle([60, 1010, 940, 1230], outline="black", width=2)
    d.text((380, 1100), "[ figure ]", font=_font(26), fill="black")
    d.text((60, 1250), "Figure 1: pipeline overview", font=_font(20), fill="black")
    d.text((450, 1340), "1", font=_font(22), fill="black")
    im.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name, fn in (("para", para), ("table", table), ("formula", formula), ("page", page)):
        p = os.path.join(args.out_dir, f"{name}.png")
        fn(p)
        print("wrote", p)


if __name__ == "__main__":
    main()
