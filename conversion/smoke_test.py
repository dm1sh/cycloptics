#!/usr/bin/env python3
"""Run the converted bundle through `litert-lm run` on test images and gate it.

A bundle that merely exists proves nothing. This runs the real runtime on the
synthetic pages from make_test_docs.py and requires the paragraph page to come
back with the words it was drawn with. Upstream's own note is that a decoder
quantized too aggressively "corrupts transcription even though the file loads",
so a load test alone would pass a broken model.

Two levels of check:

  * runtime  -- the engine loads, the vision path accepts an image, tokens come
                out. Always required.
  * content  -- the OCR reply contains enough of the known paragraph text.
                Required for fp16. For int8 it is reported as a warning, since
                upstream reports that quantization of this decoder degrades
                transcription and this is exactly the experiment.

Usage:
  python smoke_test.py --work-dir /path/to/run --docs /path/to/docs --variant fp16
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

# Words that must survive transcription. Chosen to be long and distinctive so a
# match cannot come from the model's priors alone.
MUST_HAVE = ["Quarterly", "increased", "Operating", "Contact"]
MIN_HITS = 3


def find_cli() -> str:
    for name in ("litert-lm", "litert_lm_main"):
        p = shutil.which(name)
        if p:
            return p
    raise SystemExit(
        "litert-lm not on PATH. Install litert-lm==0.19.1 (conversion/requirements.txt)."
    )


def run_one(cli: str, bundle: str, image: str, prompt: str, timeout: int) -> dict:
    cmd = [cli, "run", bundle, "--attachment", image, "--prompt", prompt]
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        rc = -1
    took = round(time.time() - t0, 1)
    text = out.strip()
    print(f"  rc={rc} {took}s  {len(text)} chars", flush=True)
    if text:
        print("  reply: " + text[:400].replace("\n", " ⏎ "), flush=True)
    if rc != 0 and err:
        print("  stderr: " + err[-800:], flush=True)
    return {
        "image": os.path.basename(image),
        "prompt": prompt,
        "returncode": rc,
        "seconds": took,
        "chars": len(text),
        "text": text,
        "stderr_tail": err[-2000:],
    }


def score(reply: str) -> dict:
    low = reply.lower()
    hits = [w for w in MUST_HAVE if w.lower() in low]
    digits = bool(re.search(r"18\.4|2,315|2315", reply))
    return {"hits": hits, "n_hits": len(hits), "numbers": digits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--variant", choices=["fp16", "int8"], default="fp16")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    work = os.path.abspath(args.work_dir)
    bundle_dir = os.path.join(work, "bundle")
    names = sorted(f for f in os.listdir(bundle_dir) if f.endswith(".litertlm"))
    if not names:
        raise SystemExit(f"no .litertlm in {bundle_dir}")
    bundle = os.path.join(bundle_dir, names[0])

    cli = find_cli()
    results = []
    plan = [
        ("para.png", "OCR:"),
        ("table.png", "Table Recognition:"),
        ("formula.png", "Formula Recognition:"),
        ("page.png", "OCR:"),
    ]
    for name, prompt in plan:
        img = os.path.join(args.docs, name)
        if not os.path.isfile(img):
            raise SystemExit(f"missing test image {img}; run make_test_docs.py first")
        results.append(run_one(cli, bundle, img, prompt, args.timeout))

    para = next(r for r in results if r["image"] == "para.png")
    s = score(para["text"])
    runtime_ok = all(r["returncode"] == 0 and r["chars"] > 0 for r in results)
    content_ok = s["n_hits"] >= MIN_HITS

    report = {
        "bundle": bundle,
        "bundle_bytes": os.path.getsize(bundle),
        "variant": args.variant,
        "cli": cli,
        "runs": results,
        "paragraph_score": s,
        "runtime_ok": runtime_ok,
        "content_ok": content_ok,
    }
    path = os.path.join(work, "smoke_test.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSMOKE runtime_ok={runtime_ok} content_ok={content_ok} "
          f"hits={s['n_hits']}/{len(MUST_HAVE)} numbers={s['numbers']}", flush=True)
    print(f"report: {path}", flush=True)

    if not runtime_ok:
        raise SystemExit("FAILED: the runtime could not produce output for every test image")
    if not content_ok:
        msg = (f"paragraph transcription lost the known text "
               f"({s['n_hits']}/{len(MUST_HAVE)} markers found)")
        if args.variant == "fp16":
            raise SystemExit("FAILED: " + msg + ". fp16 is the proven path; "
                             "this means the conversion, not the quantization, is wrong.")
        print("::warning::" + msg + ". int8 is experimental; publishing as a pre-release.",
              flush=True)
    print("SMOKE_DONE", flush=True)


if __name__ == "__main__":
    main()
