#!/usr/bin/env python3
"""Emit compact V4 decode fixtures for the Kotlin host test.

The raw tensors are 300x300 float matrices twice over, about 700 KB per page.
Committing those would put several megabytes of opaque binary in the repo, so
this reduces each case to the queries that can actually survive a threshold:
rows scoring above --min-score, their query ids renumbered densely, and the two
relation matrices sliced to those ids. The decode logic is unchanged -- it is
the same problem with the dead queries removed -- and the script asserts that
the reduced decode gives byte-identical regions to the full one.

Output is a line-based text format the Kotlin test parses without a JSON
dependency, plus the expected regions.

  python conversion/make_layout_fixtures.py --onnx <m.onnx> --images <dir> \
      --out tests/fixtures/layout_v4
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layout_reference import LABELS, decode, preprocess  # noqa: E402


def reduce_case(out, min_score):
    rows = np.asarray(out[0], dtype=np.float64)
    qi = np.asarray(out[2])[0].astype(np.int64)
    rel = np.asarray(out[3])[0].astype(np.float64)
    roor = np.asarray(out[4])[0].astype(np.float64)

    sel = np.flatnonzero(rows[:, 1] > min_score)
    if len(sel) == 0:
        sel = np.array([int(np.argmax(rows[:, 1]))])
    used = np.unique(qi[sel])
    remap = {int(q): k for k, q in enumerate(used)}
    sub_rows = rows[sel]
    sub_qi = np.array([remap[int(q)] for q in qi[sel]], dtype=np.int64)
    sub_rel = rel[np.ix_(used, used)]
    sub_roor = roor[np.ix_(used, used)]
    return sub_rows, sub_qi, sub_rel, sub_roor, len(used)


def write_case(path, name, w, h, thresholds, sub_rows, sub_qi, sub_rel, sub_roor, nq, expectations):
    with open(path, "w") as f:
        f.write("V4FIX 1\n")
        f.write(f"name {name}\n")
        f.write(f"size {w} {h}\n")
        f.write(f"rows {len(sub_rows)}\n")
        f.write(f"queries {nq}\n")
        for r in sub_rows:
            f.write("r " + " ".join(f"{v:.6f}" for v in r) + "\n")
        f.write("qi " + " ".join(str(int(v)) for v in sub_qi) + "\n")
        for mat, tag in ((sub_rel, "rel"), (sub_roor, "roor")):
            for i in range(nq):
                f.write(f"{tag} " + " ".join(f"{v:.6f}" for v in mat[i]) + "\n")
        for thr, regions, stats in expectations:
            f.write(f"expect {thr:.2f} {stats['aboveThreshold']} {stats['afterNms']} "
                    f"{stats['droppedFullPage']} {len(regions)}\n")
            for r in regions:
                b = r["box"]
                f.write(f"e {r['labelIndex']} {r['score']:.6f} "
                        f"{b[0]:.1f} {b[1]:.1f} {b[2]:.1f} {b[3]:.1f} {r['order']} {r['row']}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--thresholds", default="0.3,0.5,0.7")
    args = ap.parse_args()

    import onnxruntime as ort
    from PIL import Image

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    os.makedirs(args.out, exist_ok=True)
    thresholds = [float(t) for t in args.thresholds.split(",")]
    if any(t <= args.min_score for t in thresholds):
        raise SystemExit("every test threshold must exceed --min-score")

    total = 0
    for name in sorted(os.listdir(args.images)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        im = Image.open(os.path.join(args.images, name)).convert("RGB")
        w, h = im.size
        out = sess.run(None, {
            "im_shape": np.array([[800.0, 800.0]], dtype=np.float32),
            "image": preprocess(im),
            "scale_factor": np.array([[800.0 / h, 800.0 / w]], dtype=np.float32),
        })
        sr, sq, srel, sroor, nq = reduce_case(out, args.min_score)

        expectations = []
        for thr in thresholds:
            full_regions, full_stats = decode(out, w, h, thr)
            sub_regions, sub_stats = decode([sr, None, sq[None], srel[None], sroor[None]],
                                            w, h, thr)
            # Same regions, only the raw row index differs after reduction.
            a = [{k: v for k, v in r.items() if k != "row"} for r in full_regions]
            b = [{k: v for k, v in r.items() if k != "row"} for r in sub_regions]
            if a != b:
                raise SystemExit(f"{name} @ {thr}: reduction changed the decode\n{a}\n{b}")
            expectations.append((thr, sub_regions, {
                "aboveThreshold": full_stats["kept"],
                "afterNms": full_stats["after_nms"],
                "droppedFullPage": full_stats["dropped_large"],
            }))

        stem = os.path.splitext(name)[0]
        path = os.path.join(args.out, f"{stem}.txt")
        write_case(path, stem, w, h, thresholds, sr, sq, srel, sroor, nq, expectations)
        size = os.path.getsize(path)
        total += size
        counts = ", ".join(f"{t}:{len(r)}" for t, r, _ in expectations)
        print(f"{stem}: {len(sr)} rows, {nq} queries, {size/1024:.1f} KB, regions {counts}")

    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(
            "# PP-DocLayoutV4 decode fixtures\n\n"
            "Generated by `conversion/make_layout_fixtures.py` from the official\n"
            "`PaddlePaddle/PP-DocLayoutV4_onnx` export, decoded by\n"
            "`conversion/layout_reference.py` (a transcription of PaddleX's\n"
            "`layout_analysis` post-process, Apache-2.0).\n\n"
            "Each `.txt` holds the reduced detection rows, the query index vector and\n"
            "the two relation matrices, followed by the expected regions at several\n"
            "thresholds. Queries that cannot pass any tested threshold are removed and\n"
            "the ids renumbered; the generator asserts the reduction does not change\n"
            "the result. `row` is the index into the reduced rows.\n\n"
            "Regenerate with:\n\n"
            "```bash\n"
            "python conversion/make_layout_fixtures.py \\\n"
            "  --onnx pp-doclayoutv4.onnx --images <dir> --out tests/fixtures/layout_v4\n"
            "```\n\n"
            "Run the Kotlin side with `tests/layout_v4_check.kt`.\n"
        )
    print(f"\ntotal {total/1024:.1f} KB in {args.out}")


if __name__ == "__main__":
    main()
