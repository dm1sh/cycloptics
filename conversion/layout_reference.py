#!/usr/bin/env python3
"""Decode PP-DocLayoutV4 ONNX outputs and emit fixtures for the Kotlin port.

This is the Python side of the parity test. It transcribes the official PaddleX
post-process for the 4-point V4 export:

  outputs  _0 [300,10]  class, score, TL, TR, BR, BL  (source page pixels)
           _1 [1]       int32 rows per page
           _2 [1,300]   int64 query index (NOT a permutation: duplicates)
           _3 [1,300,300] relative-order logits (antisymmetric)
           _4 [1,300,300] reading-order logits (diagonal masked to ~-1e4)
           _5 [1,5]     roll degrees, quadrant confidence, shear, keystone x/y

  pipeline round boxes -> score threshold -> reading order -> quad NMS
           (0.6 same class / 0.98 cross class) -> drop near-full-page images
           -> sort by rank -> quad to AABB

Sources (Apache-2.0, PaddlePaddle/PaddleX):
  paddlex/inference/models/layout_analysis/utils.py       reading order
  paddlex/inference/models/layout_analysis/processors.py  nms_quad, area policy

Usage:
  python conversion/layout_reference.py --onnx <model.onnx> --images <dir> \
      --out tests/fixtures/layout_v4
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

LABELS = [
    "abstract", "algorithm", "aside_text", "chart", "content",
    "display_formula", "doc_title", "figure_title", "footer", "footer_image",
    "footnote", "formula_number", "header", "header_image", "image",
    "inline_formula", "number", "paragraph_title", "reference", "reference_content",
    "seal", "table", "text", "vertical_text", "vision_footnote",
]
IMAGE_CLASS = LABELS.index("image")


# ---------------------------------------------------------------- reading order

def find_cycle(n, edges):
    graph = defaultdict(list)
    for i, j in edges:
        graph[i].append(j)
    visited = [False] * n
    rec = [False] * n

    def dfs(v, path):
        visited[v] = True
        rec[v] = True
        path.append(v)
        for nb in graph[v]:
            if not visited[nb]:
                got = dfs(nb, path)
                if got is not None:
                    return got
            elif rec[nb]:
                return path[path.index(nb):]
        path.pop()
        rec[v] = False
        return None

    for node in range(n):
        if not visited[node]:
            c = dfs(node, [])
            if c:
                return c
    return None


def remove_cycles(n, edges):
    edges = dict(edges)
    while True:
        cycle = find_cycle(n, edges)
        if cycle is None:
            break
        best, conf = None, 1e8
        for i, j in zip(cycle, cycle[1:] + cycle[:1]):
            if (i, j) in edges and edges[(i, j)] < conf:
                best, conf = (i, j), edges[(i, j)]
        if best is not None:
            del edges[best]
    return list(edges)


def topo_sort(n, edges, rel):
    indeg = [0] * n
    graph = defaultdict(list)
    for i, j in edges:
        graph[i].append(j)
        indeg[j] += 1
    cand = [i for i in range(n) if indeg[i] == 0]
    out = []
    while cand:
        if len(cand) == 1:
            best = cand[0]
        else:
            best, bs = None, -1.0
            for c in cand:
                s = sum(rel[c][o] for o in cand if o != c)
                if s > bs or (s == bs and (best is None or c < best)):
                    bs, best = s, c
        cand.remove(best)
        out.append(best)
        for nb in graph[best]:
            indeg[nb] -= 1
            if indeg[nb] == 0:
                cand.append(nb)
    return out


def components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


def order_single(roor, rel):
    n = roor.shape[0]
    cand = roor > 0
    np.fill_diagonal(cand, False)
    edges = {(int(i), int(j)): float(roor[i, j]) for i, j in zip(*np.nonzero(cand))}
    dag = remove_cycles(n, edges)
    comps = components(n, dag)

    # Stable sigmoid: masked logits reach +-1e4 and overflow exp(-x).
    scores = np.where(rel >= 0,
                      1.0 / (1.0 + np.exp(-np.abs(rel))),
                      np.exp(-np.abs(rel)) / (1.0 + np.exp(-np.abs(rel))))
    np.fill_diagonal(scores, 0.0)
    votes = scores.sum(axis=0)

    seqs = {}
    for ci, comp in enumerate(comps):
        if len(comp) == 1:
            seqs[ci] = list(comp)
            continue
        sc = sorted(comp)
        o2n = {o: k for k, o in enumerate(sc)}
        cs = set(comp)
        local_edges = [(o2n[u], o2n[v]) for u, v in dag if u in cs and v in cs]
        local_rel = scores[np.ix_(sc, sc)]
        seqs[ci] = [sc[i] for i in topo_sort(len(comp), local_edges, local_rel)]

    avgs = sorted(((float(np.mean([votes[x] for x in comp])), ci)
                   for ci, comp in enumerate(comps)), key=lambda t: t[0])
    seq = []
    for _, ci in avgs:
        seq.extend(seqs[ci])
    pos = np.zeros(n, dtype=np.int64)
    for rank, node in enumerate(seq):
        pos[node] = rank
    return pos


def compute_reading_order(qi, rel, roor):
    k = len(qi)
    if k <= 1:
        return np.zeros(k, dtype=np.int64)
    uniq, inv = np.unique(qi, return_inverse=True)
    pos = order_single(roor[uniq][:, uniq], rel[uniq][:, uniq])
    return pos[inv]


# ---------------------------------------------------------------- quad geometry

def quad_area(q):
    p = np.asarray(q, dtype=np.float64).reshape(4, 2)
    a = 0.0
    for i in range(4):
        j = (i + 1) % 4
        a += p[i][0] * p[j][1] - p[j][0] * p[i][1]
    return abs(a) / 2.0


def poly_area(p):
    if len(p) < 3:
        return 0.0
    a = 0.0
    for i in range(len(p)):
        j = (i + 1) % len(p)
        a += p[i][0] * p[j][1] - p[j][0] * p[i][1]
    return abs(a) / 2.0


def clip(subject, clipper):
    """Sutherland-Hodgman. Both quads are convex, so this is exact and matches
    shapely's intersection area to float precision without a geometry library."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def inter(p1, p2, a, b):
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = a
        x4, y4 = b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(den) < 1e-12:
            return p2
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    cp = [tuple(map(float, p)) for p in np.asarray(clipper).reshape(4, 2)]
    if poly_area(cp) > 0:
        # Normalise to counter-clockwise in screen coords (y down) so the
        # half-plane test keeps the interior.
        s = sum(cp[i][0] * cp[(i + 1) % 4][1] - cp[(i + 1) % 4][0] * cp[i][1]
                for i in range(4))
        if s < 0:
            cp = cp[::-1]
    out = [tuple(map(float, p)) for p in np.asarray(subject).reshape(4, 2)]
    for i in range(4):
        a, b = cp[i], cp[(i + 1) % 4]
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    out.append(inter(prev, cur, a, b))
                out.append(cur)
            elif inside(prev, a, b):
                out.append(inter(prev, cur, a, b))
    return out


def quad_iou(a, b, area_a, area_b):
    ea = np.asarray(a).reshape(4, 2)
    eb = np.asarray(b).reshape(4, 2)
    if (ea[:, 0].max() <= eb[:, 0].min() or eb[:, 0].max() <= ea[:, 0].min()
            or ea[:, 1].max() <= eb[:, 1].min() or eb[:, 1].max() <= ea[:, 1].min()):
        return 0.0
    inter = poly_area(clip(ea, eb))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- post-process

def decode(out, w, h, threshold=0.5):
    rows = np.asarray(out[0], dtype=np.float64)
    qi = np.asarray(out[2])[0].astype(np.int64)
    rel = np.asarray(out[3])[0].astype(np.float64)
    roor = np.asarray(out[4])[0].astype(np.float64)

    quads = rows[:, 2:10].copy()
    boxes = rows[:, :6].copy()
    boxes[:, 2] = quads[:, [0, 2, 4, 6]].min(axis=1)
    boxes[:, 3] = quads[:, [1, 3, 5, 7]].min(axis=1)
    boxes[:, 4] = quads[:, [0, 2, 4, 6]].max(axis=1)
    boxes[:, 5] = quads[:, [1, 3, 5, 7]].max(axis=1)
    boxes[:, 2:6] = np.round(boxes[:, 2:6])

    keep = np.flatnonzero((boxes[:, 1] > threshold) & (boxes[:, 0] > -1))
    if len(keep) == 0:
        return [], {"kept": 0}
    above_threshold = len(keep)
    boxes, quads = boxes[keep], quads[keep]
    order = compute_reading_order(qi[keep], rel, roor)

    areas = np.array([quad_area(q) for q in quads])
    idx = np.argsort(boxes[:, 1])[::-1].tolist()
    selected = []
    while idx:
        cur = idx.pop(0)
        selected.append(cur)
        rest = []
        for i in idx:
            v = quad_iou(quads[cur], quads[i], areas[cur], areas[i])
            thr = 0.6 if boxes[cur, 0] == boxes[i, 0] else 0.98
            if v < thr:
                rest.append(i)
        idx = rest

    boxes, quads, order, keep = (boxes[selected], quads[selected],
                                 order[selected], keep[selected])
    after_nms = len(boxes)

    dropped_large = 0
    if len(boxes) > 1:
        thr = 0.82 if w > h else 0.93
        is_img = boxes[:, 0] == IMAGE_CLASS
        large = np.zeros(len(boxes), dtype=bool)
        for t in np.flatnonzero(is_img):
            large[t] = quad_area(quads[t]) > thr * w * h
        if not large.all():
            dropped_large = int(large.sum())
            boxes, quads, order, keep = (boxes[~large], quads[~large],
                                         order[~large], keep[~large])

    seq = np.argsort(order, kind="stable")
    regions = []
    for t in seq:
        q = quads[t]
        x1 = float(np.clip(round(q[[0, 2, 4, 6]].min()), 0, w))
        y1 = float(np.clip(round(q[[1, 3, 5, 7]].min()), 0, h))
        x2 = float(np.clip(round(q[[0, 2, 4, 6]].max()), 0, w))
        y2 = float(np.clip(round(q[[1, 3, 5, 7]].max()), 0, h))
        if x2 <= x1 or y2 <= y1:
            continue
        ci = int(boxes[t, 0])
        regions.append({
            "label": LABELS[ci] if 0 <= ci < len(LABELS) else str(ci),
            "labelIndex": ci,
            "score": round(float(boxes[t, 1]), 6),
            "box": [x1, y1, x2, y2],
            "order": int(order[t]),
            "row": int(keep[t]),
            "quad": [round(float(v), 4) for v in q],
        })
    # `keep` is rebound by NMS and the area policy, so the threshold count has
    # to be captured before those run.
    stats = {"kept": above_threshold, "final": int(len(keep)), "after_nms": after_nms,
             "dropped_large": dropped_large, "regions": len(regions)}
    return regions, stats


def preprocess(im, size=800):
    """x/255 BEFORE the resize, then clip the bicubic overshoot.

    Resizing uint8 first and dividing afterwards drifts by up to 1/255 per
    channel, which is enough to permute the reading order on dense pages.
    """
    from PIL import Image
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    # Float resize via PIL "F" mode per channel keeps the pre-scaled values.
    chans = []
    for c in range(3):
        f = Image.fromarray(a[:, :, c], mode="F").resize((size, size), Image.BICUBIC)
        chans.append(np.asarray(f, dtype=np.float32))
    x = np.clip(np.stack(chans, axis=0), 0.0, 1.0)[None]
    return np.ascontiguousarray(x, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    os.makedirs(args.out, exist_ok=True)

    index = []
    for name in sorted(os.listdir(args.images)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        im = Image.open(os.path.join(args.images, name)).convert("RGB")
        w, h = im.size
        x = preprocess(im)
        out = sess.run(None, {
            "im_shape": np.array([[800.0, 800.0]], dtype=np.float32),
            "image": x,
            "scale_factor": np.array([[800.0 / h, 800.0 / w]], dtype=np.float32),
        })
        regions, stats = decode(out, w, h, args.threshold)
        stem = os.path.splitext(name)[0]
        # Raw tensors, so the Kotlin test exercises the decode and not just the
        # final answer: it can replay any threshold against the same outputs.
        np.savez_compressed(
            os.path.join(args.out, f"{stem}_raw.npz"),
            rows=np.asarray(out[0], dtype=np.float32),
            qi=np.asarray(out[2])[0].astype(np.int64),
            rel=np.asarray(out[3])[0].astype(np.float32),
            roor=np.asarray(out[4])[0].astype(np.float32),
            warp=np.asarray(out[5])[0].astype(np.float32),
        )
        fixture = {"image": name, "width": w, "height": h,
                   "threshold": args.threshold, "stats": stats, "regions": regions}
        with open(os.path.join(args.out, f"{stem}.json"), "w") as f:
            json.dump(fixture, f, indent=2)
        index.append({"name": stem, **stats})
        print(f"{name}: {stats}")
        for r in regions:
            print(f"   #{r['order']:2} {r['label']:18} {r['score']:.3f} {r['box']}")

    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump({"model": os.path.basename(args.onnx), "cases": index}, f, indent=2)
    print(f"\nwrote {len(index)} fixtures to {args.out}")


if __name__ == "__main__":
    main()
