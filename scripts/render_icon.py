#!/usr/bin/env python3
"""Render the Cycloptics launcher icon and F-Droid store graphics.

The geometry here mirrors app/src/main/res/drawable/ic_launcher_foreground.xml
so the vector adaptive icon and the raster fallbacks stay in sync. Everything is
drawn procedurally: no binary art is committed that cannot be regenerated, which
keeps the F-Droid reproducible-build story simple.

    python3 scripts/render_icon.py
"""
from __future__ import annotations

import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SS = 4  # supersampling factor

BG_STOPS = [(0.0, (0x43, 0x55, 0xB9)), (0.55, (0x2A, 0x3E, 0xA0)), (1.0, (0x16, 0x20, 0x5E))]
WHITE = (255, 255, 255, 255)
FOLD = (0xC9, 0xCE, 0xF2, 255)
EYE = (0x16, 0x20, 0x5E, 255)
IRIS = (0xFF, 0xB8, 0x68, 255)
PUPIL = (0x10, 0x17, 0x3F, 255)
LINE1 = (0x43, 0x55, 0xB9, 255)
LINE2 = (0x9A, 0xA4, 0xE0, 255)


def lerp_stops(t: float):
    for i in range(len(BG_STOPS) - 1):
        t0, c0 = BG_STOPS[i]
        t1, c1 = BG_STOPS[i + 1]
        if t0 <= t <= t1:
            k = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return tuple(round(c0[j] + (c1[j] - c0[j]) * k) for j in range(3)) + (255,)
    return BG_STOPS[-1][1] + (255,)


def gradient(size: int) -> Image.Image:
    """Diagonal gradient from (12,8) to (96,104) in 108-unit icon space."""
    small = 128
    img = Image.new("RGBA", (small, small))
    px = img.load()
    ax, ay, bx, by = 12 / 108 * small, 8 / 108 * small, 96 / 108 * small, 104 / 108 * small
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    for y in range(small):
        for x in range(small):
            t = ((x - ax) * dx + (y - ay) * dy) / denom
            px[x, y] = lerp_stops(max(0.0, min(1.0, t)))
    return img.resize((size, size), Image.LANCZOS)


def cubic(p0, p1, p2, p3, steps=48):
    out = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


def draw_mark(base: Image.Image, size: int, mono: bool = False):
    """Draw page + eye + text lines onto `base`, in 108-unit coordinates."""
    s = size * SS / 108.0
    layer = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def P(x, y):
        return (x * s, y * s)

    def rect(x0, y0, x1, y1, r, fill):
        d.rounded_rectangle([P(x0, y0), P(x1, y1)], radius=r * s, fill=fill)

    def circle(cx, cy, r, fill):
        d.ellipse([P(cx - r, cy - r), P(cx + r, cy + r)], fill=fill)

    page = WHITE if not mono else (255, 255, 255, 255)
    rect(31, 23, 76, 85, 5, page)

    # Punch the folded corner out of the page, then draw the fold itself.
    cut = Image.new("L", layer.size, 0)
    ImageDraw.Draw(cut).polygon([P(64, 22.4), P(77, 22.4), P(77, 35.4)], fill=255)
    alpha = layer.getchannel("A")
    alpha = Image.composite(Image.new("L", layer.size, 0), alpha, cut)
    layer.putalpha(alpha)
    d = ImageDraw.Draw(layer)
    if not mono:
        d.polygon([P(64, 23), P(76, 35), P(64, 35)], fill=FOLD)

    lens = cubic((36.5, 50), (42, 39.5), (65, 39.5), (70.5, 50))
    lens += cubic((70.5, 50), (65, 60.5), (42, 60.5), (36.5, 50))
    d.polygon([P(x, y) for x, y in lens], fill=EYE if not mono else (255, 255, 255, 255))

    if mono:
        circle(53.5, 50, 4.0, (0, 0, 0, 0))
        # Re-punch the pupil so the silhouette reads as an eye.
        hole = Image.new("L", layer.size, 0)
        ImageDraw.Draw(hole).ellipse([P(49.5, 46), P(57.5, 54)], fill=255)
        a = layer.getchannel("A")
        layer.putalpha(Image.composite(Image.new("L", layer.size, 0), a, hole))
        d = ImageDraw.Draw(layer)
    else:
        circle(53.5, 50, 7.6, IRIS)
        circle(53.5, 50, 3.5, PUPIL)
        circle(50.8, 47.2, 1.7, WHITE)

    rect(38, 67, 69, 70.2, 1.6, LINE1 if not mono else (255, 255, 255, 255))
    rect(38, 74, 58, 77.2, 1.6, LINE2 if not mono else (255, 255, 255, 255))

    layer = layer.resize((size, size), Image.LANCZOS)
    base.alpha_composite(layer)


def launcher(size: int, round_icon: bool) -> Image.Image:
    img = gradient(size)
    draw_mark(img, size)
    if round_icon:
        mask = Image.new("L", (size * SS, size * SS), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, size * SS - 1, size * SS - 1], fill=255)
        img.putalpha(mask.resize((size, size), Image.LANCZOS))
    return img


def store_icon(size: int = 512) -> Image.Image:
    img = gradient(size)
    draw_mark(img, size)
    # Store icons are shown as-is; round the corners the way Play/F-Droid do.
    mask = Image.new("L", (size * SS, size * SS), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, size * SS - 1, size * SS - 1], radius=int(size * SS * 0.18), fill=255
    )
    img.putalpha(mask.resize((size, size), Image.LANCZOS))
    return img


def feature_graphic(w: int = 1024, h: int = 500) -> Image.Image:
    img = Image.new("RGBA", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = lerp_stops(max(0.0, min(1.0, (x / w * 0.7 + y / h * 0.3))))
    icon = launcher(300, False)
    img.alpha_composite(icon, (64, 100))

    d = ImageDraw.Draw(img)
    bold = load_font(76, bold=True)
    regular = load_font(30)
    d.text((404, 168), "Cycloptics", font=bold, fill=(255, 255, 255, 255))
    d.text((406, 262), "On-device document OCR", font=regular, fill=(0xDE, 0xE0, 0xFF, 255))
    d.text((406, 304), "PaddleOCR-VL 1.6 + PP-DocLayoutV3", font=regular, fill=(0xFF, 0xB8, 0x68, 255))
    return img


def load_font(size: int, bold: bool = False):
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for n in names:
        if os.path.exists(n):
            return ImageFont.truetype(n, size)
    return ImageFont.load_default()


def main():
    res = ROOT / "app/src/main/res"
    for bucket, px in [("mdpi", 48), ("hdpi", 72), ("xhdpi", 96), ("xxhdpi", 144), ("xxxhdpi", 192)]:
        out = res / f"mipmap-{bucket}"
        out.mkdir(parents=True, exist_ok=True)
        launcher(px, False).save(out / "ic_launcher.png", optimize=True)
        launcher(px, True).save(out / "ic_launcher_round.png", optimize=True)

    images = ROOT / "metadata/en-US/images"
    images.mkdir(parents=True, exist_ok=True)
    store_icon(512).save(images / "icon.png", optimize=True)
    feature_graphic().convert("RGB").save(images / "featureGraphic.png", optimize=True)
    print("icons written")


if __name__ == "__main__":
    main()
