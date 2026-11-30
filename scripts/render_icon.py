#!/usr/bin/env python3
"""Render the Cycloptics launcher icon and store graphics.

Design rules come from Android's adaptive-icon guidance
(developer.android.com/develop/ui/compose/system/icon_design_adaptive):

  * every layer is 108 x 108 dp;
  * the outer 18 dp on each side is reserved for masking and parallax;
  * the logo must be at least 48 dp and must not exceed the inner 66 dp,
    which is the region no OEM mask ever clips.

The previous mark ignored the last rule: a 62 dp-tall page reached a radius of
~38 dp from the centre, so a circular mask cut its corners off. Everything here
is checked against a 33 dp radius (66 dp diameter) before it is written, and the
script fails if any point escapes.

The mark itself is a friendly one-eyed reader with a page behind its shoulder:
flat colours, no gradients, and the eye belongs to a face rather than being
drawn inside the document.

Geometry is defined once, in 108-unit space, and emitted both as vector XML and
as raster fallbacks so the two can never drift apart.

    python3 scripts/render_icon.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "app/src/main/res"
SS = 4                      # supersampling factor
CENTRE = 54.0
SAFE_R = 33.0               # 66 dp safe zone, as a radius
MARGIN = 1.0                # keep this much clear of the safe-zone edge

# ---------------------------------------------------------------- palette
# Flat fills only.
BG      = "#4355B9"         # indigo
PAGE    = "#FFFFFF"
FOLD    = "#C9CEF2"
LINE_A  = "#4355B9"
LINE_B  = "#9AA4E0"
FACE    = "#FFB868"         # warm amber
SCLERA  = "#FFFFFF"
IRIS    = "#2A3EA0"
PUPIL   = "#10173F"
GLINT   = "#FFFFFF"
SMILE   = "#6B3A00"

# --------------------------------------------------------------- geometry
# Page behind the head, upper right.
PAGE_BOX = (55.0, 30.0, 74.0, 54.0)     # x0, y0, x1, y1
PAGE_R = 3.0
FOLD_SIZE = 6.0

# The reader.
FACE_C = (47.0, 61.0)
FACE_R = 21.0
EYE_C = (47.0, 55.0)
EYE_R = 9.5
IRIS_R = 5.2
PUPIL_R = 2.5
GLINT_C = (44.6, 52.6)
GLINT_R = 1.25
SMILE_P0 = (39.0, 67.5)
SMILE_P1 = (55.0, 67.5)
SMILE_DIP = 73.5
SMILE_W = 3.2


def rgba(hexstr: str, alpha: int = 255):
    h = hexstr.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def arc_points(p0, p1, dip, steps=40):
    """Quadratic curve from p0 to p1 whose midpoint sits at y=dip."""
    cx = (p0[0] + p1[0]) / 2.0
    cy = 2.0 * dip - (p0[1] + p1[1]) / 2.0
    out = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        out.append((u * u * p0[0] + 2 * u * t * cx + t * t * p1[0],
                    u * u * p0[1] + 2 * u * t * cy + t * t * p1[1]))
    return out


def check_safe_zone():
    """Fail loudly if any drawn point leaves the 66 dp safe zone."""
    pts = []
    x0, y0, x1, y1 = PAGE_BOX
    pts += [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    # circles: centre distance + radius + half the stroke where relevant
    pts.append((FACE_C[0], FACE_C[1]))
    reach = {
        "face": math.dist(FACE_C, (CENTRE, CENTRE)) + FACE_R,
        "page corners": max(math.dist(p, (CENTRE, CENTRE))
                            for p in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]),
        "smile": max(math.dist(p, (CENTRE, CENTRE))
                     for p in arc_points(SMILE_P0, SMILE_P1, SMILE_DIP)) + SMILE_W / 2,
    }
    worst = max(reach.values())
    limit = SAFE_R - MARGIN
    print("safe-zone reach (limit %.1f):" % limit)
    for k, v in sorted(reach.items(), key=lambda kv: -kv[1]):
        print("   %-14s %.2f" % (k, v))
    if worst > limit:
        sys.exit("ERROR: artwork reaches %.2f, outside the %.1f safe radius" % (worst, limit))
    # The guidance also asks for a logo of at least 48 dp across.
    xs = [x0, x1, FACE_C[0] - FACE_R, FACE_C[0] + FACE_R]
    ys = [y0, y1, FACE_C[1] - FACE_R, FACE_C[1] + FACE_R]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    print("   logo box       %.1f x %.1f dp (min 48, max 66)" % (w, h))
    if min(w, h) < 48 or max(w, h) > 66:
        sys.exit("ERROR: logo box %.1f x %.1f outside the 48..66 dp range" % (w, h))


# ---------------------------------------------------------------- drawing
def draw_art(d: ImageDraw.ImageDraw, s: float, mono: bool = False):
    """Draw the mark. s converts 108-space units to pixels."""
    def P(x, y):
        return (x * s, y * s)

    def box(b):
        return [b[0] * s, b[1] * s, b[2] * s, b[3] * s]

    white = (255, 255, 255, 255)
    x0, y0, x1, y1 = PAGE_BOX

    if mono:
        # Line art: the page is an outline so it stays distinct from the face.
        d.rounded_rectangle(box(PAGE_BOX), radius=PAGE_R * s,
                            outline=white, width=int(2.4 * s))
        for i, (a, b) in enumerate([(0.22, 0.78), (0.22, 0.62)]):
            yy = y0 + 6.0 + i * 5.0
            d.line([P(x0 + (x1 - x0) * a, yy), P(x0 + (x1 - x0) * b, yy)],
                   fill=white, width=int(2.0 * s))
        # Face as a ring, so the features sit on transparency.
        d.ellipse(box((FACE_C[0] - FACE_R, FACE_C[1] - FACE_R,
                       FACE_C[0] + FACE_R, FACE_C[1] + FACE_R)),
                  outline=white, width=int(2.6 * s))
        d.ellipse(box((EYE_C[0] - EYE_R, EYE_C[1] - EYE_R,
                       EYE_C[0] + EYE_R, EYE_C[1] + EYE_R)),
                  outline=white, width=int(2.4 * s))
        d.ellipse(box((EYE_C[0] - PUPIL_R, EYE_C[1] - PUPIL_R,
                       EYE_C[0] + PUPIL_R, EYE_C[1] + PUPIL_R)), fill=white)
        pts = [P(*p) for p in arc_points(SMILE_P0, SMILE_P1, SMILE_DIP)]
        d.line(pts, fill=white, width=int(SMILE_W * s), joint="curve")
        return

    # Page, with a folded top-right corner.
    d.rounded_rectangle(box(PAGE_BOX), radius=PAGE_R * s, fill=rgba(PAGE))
    fx = x1 - FOLD_SIZE
    d.polygon([P(fx, y0), P(x1, y0 + FOLD_SIZE), P(fx, y0 + FOLD_SIZE)], fill=rgba(FOLD))
    # Two lines of "recognised" text on the visible part of the page.
    d.rounded_rectangle(box((x0 + 3.5, y0 + 4.0, x1 - 8.0, y0 + 6.0)),
                        radius=1.0 * s, fill=rgba(LINE_A))
    d.rounded_rectangle(box((x0 + 3.5, y0 + 8.5, x1 - 4.0, y0 + 10.5)),
                        radius=1.0 * s, fill=rgba(LINE_B))

    # The reader's head.
    d.ellipse(box((FACE_C[0] - FACE_R, FACE_C[1] - FACE_R,
                   FACE_C[0] + FACE_R, FACE_C[1] + FACE_R)), fill=rgba(FACE))
    # One eye.
    d.ellipse(box((EYE_C[0] - EYE_R, EYE_C[1] - EYE_R,
                   EYE_C[0] + EYE_R, EYE_C[1] + EYE_R)), fill=rgba(SCLERA))
    d.ellipse(box((EYE_C[0] - IRIS_R, EYE_C[1] - IRIS_R,
                   EYE_C[0] + IRIS_R, EYE_C[1] + IRIS_R)), fill=rgba(IRIS))
    d.ellipse(box((EYE_C[0] - PUPIL_R, EYE_C[1] - PUPIL_R,
                   EYE_C[0] + PUPIL_R, EYE_C[1] + PUPIL_R)), fill=rgba(PUPIL))
    d.ellipse(box((GLINT_C[0] - GLINT_R, GLINT_C[1] - GLINT_R,
                   GLINT_C[0] + GLINT_R, GLINT_C[1] + GLINT_R)), fill=rgba(GLINT))
    # A smile, drawn as a round-capped curve.
    pts = [P(*p) for p in arc_points(SMILE_P0, SMILE_P1, SMILE_DIP)]
    d.line(pts, fill=rgba(SMILE), width=int(SMILE_W * s), joint="curve")
    r = SMILE_W * s / 2
    for (px, py) in (pts[0], pts[-1]):
        d.ellipse([px - r, py - r, px + r, py + r], fill=rgba(SMILE))


def render_layer(size: int, mono: bool = False, background: bool = True) -> Image.Image:
    """A full 108-unit layer rendered at `size` pixels."""
    big = size * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    s = big / 108.0
    if background:
        d.rectangle([0, 0, big, big], fill=rgba(BG))
    draw_art(d, s, mono=mono)
    return img.resize((size, size), Image.LANCZOS)


def masked(size: int, shape: str, mono: bool = False) -> Image.Image:
    """Preview of what a launcher actually shows: the central 72 units, masked."""
    src = render_layer(size * 2, mono=mono, background=not mono)
    # Crop the 72/108 masked viewport.
    inset = int(src.width * (18.0 / 108.0))
    src = src.crop((inset, inset, src.width - inset, src.height - inset))
    src = src.resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size * SS, size * SS), 0)
    md = ImageDraw.Draw(mask)
    if shape == "circle":
        md.ellipse([0, 0, size * SS - 1, size * SS - 1], fill=255)
    elif shape == "squircle":
        md.rounded_rectangle([0, 0, size * SS - 1, size * SS - 1],
                             radius=int(size * SS * 0.32), fill=255)
    else:
        md.rounded_rectangle([0, 0, size * SS - 1, size * SS - 1],
                             radius=int(size * SS * 0.14), fill=255)
    mask = mask.resize((size, size), Image.LANCZOS)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(src, (0, 0), mask)
    return out


def legacy(size: int) -> Image.Image:
    """Pre-API-26 bitmap: full-bleed rounded square, artwork at ~80%."""
    big = size * SS
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, big - 1, big - 1], radius=int(big * 0.18), fill=rgba(BG))
    # Draw the 108-unit mark, then scale about the centre by 108/78 so the
    # central 78 units map onto the canvas and the mark fills ~80% of it.
    tmp = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw_art(ImageDraw.Draw(tmp), big / 108.0)
    k = 108.0 / 78.0
    nw = int(big * k)
    tmp = tmp.resize((nw, nw), Image.LANCZOS)
    img.alpha_composite(tmp, (-(nw - big) // 2, -(nw - big) // 2))
    return img.resize((size, size), Image.LANCZOS)


# ------------------------------------------------------------ vector XML
def f(v: float) -> str:
    return ("%.2f" % v).rstrip("0").rstrip(".")


def circle_path(cx, cy, r) -> str:
    return (f"M{f(cx)},{f(cy)} m{f(-r)},0 a{f(r)},{f(r)} 0 1 0 {f(2*r)},0 "
            f"a{f(r)},{f(r)} 0 1 0 {f(-2*r)},0")


def round_rect_path(x0, y0, x1, y1, r) -> str:
    return (f"M{f(x0+r)},{f(y0)} L{f(x1-r)},{f(y0)} A{f(r)},{f(r)} 0 0 1 {f(x1)},{f(y0+r)} "
            f"L{f(x1)},{f(y1-r)} A{f(r)},{f(r)} 0 0 1 {f(x1-r)},{f(y1)} "
            f"L{f(x0+r)},{f(y1)} A{f(r)},{f(r)} 0 0 1 {f(x0)},{f(y1-r)} "
            f"L{f(x0)},{f(y0+r)} A{f(r)},{f(r)} 0 0 1 {f(x0+r)},{f(y0)} Z")


def smile_path() -> str:
    p0, p1 = SMILE_P0, SMILE_P1
    cx = (p0[0] + p1[0]) / 2.0
    cy = 2.0 * SMILE_DIP - (p0[1] + p1[1]) / 2.0
    return f"M{f(p0[0])},{f(p0[1])} Q{f(cx)},{f(cy)} {f(p1[0])},{f(p1[1])}"


HEADER = """<?xml version="1.0" encoding="utf-8"?>
<!-- Generated by scripts/render_icon.py. Do not edit by hand. -->
"""

VECTOR_OPEN = """<vector xmlns:android="http://schemas.android.com/apk/res/android"
    android:width="108dp"
    android:height="108dp"
    android:viewportWidth="108"
    android:viewportHeight="108">
"""


def write_vectors():
    dr = RES / "drawable"
    dr.mkdir(parents=True, exist_ok=True)

    (dr / "ic_launcher_background.xml").write_text(
        HEADER + VECTOR_OPEN +
        f'    <!-- Flat fill: no gradient, per the design brief. -->\n'
        f'    <path android:pathData="M0,0h108v108h-108z" android:fillColor="{BG}" />\n'
        "</vector>\n", encoding="utf-8")

    x0, y0, x1, y1 = PAGE_BOX
    fx = x1 - FOLD_SIZE
    fg = [HEADER, "<!-- Cycloptics: a friendly one-eyed reader, page behind its shoulder.\n",
          "     All geometry sits inside the 66dp adaptive-icon safe zone. -->\n", VECTOR_OPEN]
    fg.append(f'    <path android:pathData="{round_rect_path(x0,y0,x1,y1,PAGE_R)}" android:fillColor="{PAGE}" />\n')
    fg.append(f'    <path android:pathData="M{f(fx)},{f(y0)} L{f(x1)},{f(y0+FOLD_SIZE)} L{f(fx)},{f(y0+FOLD_SIZE)} Z" android:fillColor="{FOLD}" />\n')
    fg.append(f'    <path android:pathData="{round_rect_path(x0+3.5,y0+4.0,x1-8.0,y0+6.0,1.0)}" android:fillColor="{LINE_A}" />\n')
    fg.append(f'    <path android:pathData="{round_rect_path(x0+3.5,y0+8.5,x1-4.0,y0+10.5,1.0)}" android:fillColor="{LINE_B}" />\n')
    fg.append(f'    <path android:pathData="{circle_path(*FACE_C, FACE_R)}" android:fillColor="{FACE}" />\n')
    fg.append(f'    <path android:pathData="{circle_path(*EYE_C, EYE_R)}" android:fillColor="{SCLERA}" />\n')
    fg.append(f'    <path android:pathData="{circle_path(*EYE_C, IRIS_R)}" android:fillColor="{IRIS}" />\n')
    fg.append(f'    <path android:pathData="{circle_path(*EYE_C, PUPIL_R)}" android:fillColor="{PUPIL}" />\n')
    fg.append(f'    <path android:pathData="{circle_path(*GLINT_C, GLINT_R)}" android:fillColor="{GLINT}" />\n')
    fg.append(f'    <path android:pathData="{smile_path()}" android:strokeColor="{SMILE}" '
              f'android:strokeWidth="{f(SMILE_W)}" android:strokeLineCap="round" />\n')
    fg.append("</vector>\n")
    (dr / "ic_launcher_foreground.xml").write_text("".join(fg), encoding="utf-8")

    W = "#FFFFFFFF"
    mo = [HEADER, "<!-- Themed-icon layer: single colour, line art so the system tint reads. -->\n",
          VECTOR_OPEN]
    mo.append(f'    <path android:pathData="{round_rect_path(x0,y0,x1,y1,PAGE_R)}" '
              f'android:strokeColor="{W}" android:strokeWidth="2.4" />\n')
    for i, (a, b) in enumerate([(0.22, 0.78), (0.22, 0.62)]):
        yy = y0 + 6.0 + i * 5.0
        mo.append(f'    <path android:pathData="M{f(x0+(x1-x0)*a)},{f(yy)} L{f(x0+(x1-x0)*b)},{f(yy)}" '
                  f'android:strokeColor="{W}" android:strokeWidth="2" android:strokeLineCap="round" />\n')
    mo.append(f'    <path android:pathData="{circle_path(*FACE_C, FACE_R)}" '
              f'android:strokeColor="{W}" android:strokeWidth="2.6" />\n')
    mo.append(f'    <path android:pathData="{circle_path(*EYE_C, EYE_R)}" '
              f'android:strokeColor="{W}" android:strokeWidth="2.4" />\n')
    mo.append(f'    <path android:pathData="{circle_path(*EYE_C, PUPIL_R)}" android:fillColor="{W}" />\n')
    mo.append(f'    <path android:pathData="{smile_path()}" android:strokeColor="{W}" '
              f'android:strokeWidth="{f(SMILE_W)}" android:strokeLineCap="round" />\n')
    mo.append("</vector>\n")
    (dr / "ic_launcher_monochrome.xml").write_text("".join(mo), encoding="utf-8")


DENSITIES = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}


def write_rasters():
    for dens, px in DENSITIES.items():
        d = RES / f"mipmap-{dens}"
        d.mkdir(parents=True, exist_ok=True)
        img = legacy(px)
        img.save(d / "ic_launcher.png")
        # Round variant: same art, circular mask.
        big = px * SS
        base = img.resize((big, big), Image.LANCZOS)
        m = Image.new("L", (big, big), 0)
        ImageDraw.Draw(m).ellipse([0, 0, big - 1, big - 1], fill=255)
        rnd = Image.new("RGBA", (big, big), (0, 0, 0, 0))
        rnd.paste(base, (0, 0), m.resize((px, px), Image.LANCZOS).resize((big, big), Image.LANCZOS))
        rnd.resize((px, px), Image.LANCZOS).save(d / "ic_launcher_round.png")

    meta = ROOT / "metadata/en-US/images"
    meta.mkdir(parents=True, exist_ok=True)
    legacy(512).save(meta / "icon.png")


def write_preview(path: Path):
    """Internal check: the mark under each mask shape, plus the safe zone."""
    S = 200
    pad = 18
    cap = 22                      # caption strip under each row
    head = 34                     # note along the top
    shapes = ["circle", "squircle", "square"]
    row_h = S + cap + pad
    sheet = Image.new("RGBA", (pad + (S + pad) * 3, head + row_h * 2 + pad),
                      (245, 245, 248, 255))
    d = ImageDraw.Draw(sheet)
    d.text((pad, 12), "Cycloptics icon - flat colours, artwork inside the 66dp safe zone",
           fill=(40, 40, 50, 255))
    for i, sh in enumerate(shapes):
        x = pad + i * (S + pad)
        y = head
        sheet.alpha_composite(masked(S, sh), (x, y))
        d.text((x + 4, y + S + 5), f"{sh} mask", fill=(40, 40, 50, 255))
    for i, sh in enumerate(shapes):
        x = pad + i * (S + pad)
        y = head + row_h
        tile = Image.new("RGBA", (S, S), (225, 228, 240, 255))
        tile.alpha_composite(masked(S, sh, mono=True))
        sheet.alpha_composite(tile, (x, y))
        d.text((x + 4, y + S + 5), f"monochrome / {sh}", fill=(40, 40, 50, 255))
    sheet.save(path)


def main():
    check_safe_zone()
    write_vectors()
    write_rasters()
    out = ROOT.parent / "icon_preview.png"
    write_preview(out)
    print("vectors + %d raster densities written" % len(DENSITIES))
    print("preview:", out)


if __name__ == "__main__":
    main()
