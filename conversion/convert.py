"""PaddleOCR-VL -> LiteRT-LM (.litertlm), end to end.

    python conversion/convert.py --work-dir .cache/v18 --variant fp16
    python conversion/convert.py --work-dir .cache/v18 --stage vision --image-size 560

Stages, in order: download, prep, decoder, vision, bundle. Each is a separate
process so a failure leaves the previous stages' artefacts on disk and the run
can be resumed with --stage. Every stage writes a JSON report next to its output.

All model weights and intermediate artefacts live under --work-dir. Point it at
a cache directory, never at a checked-out tree: the fp16 path needs roughly
12 GB of scratch (2 GB source + 1 GB re-hosted decoder + 4 GB tflites + 1.4 GB
bundle) and none of it belongs in git.

Memory: the real 0.9B model is loaded in fp32 for the parity gates, so the
conversion needs about 8 GB of RAM. It will not run on a 2 GB machine; use
--self-test to exercise the pipeline plumbing on a tiny random model instead.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["download", "prep", "decoder", "vision", "bundle"]


def run(cmd: list[str], log_path: str) -> None:
    print("+ " + " ".join(cmd), flush=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        code = proc.wait()
    if code != 0:
        raise SystemExit(f"stage failed (exit {code}); full log: {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="PaddlePaddle/PaddleOCR-VL-1.8")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--image-size", type=int, default=560)
    ap.add_argument("--cache", type=int, default=4096)
    ap.add_argument("--prefill", default="128,512,1024")
    ap.add_argument("--variant", default="fp16", choices=["fp16", "int8"])
    ap.add_argument("--stage", default="all", choices=["all"] + STAGES)
    ap.add_argument("--name", default=None)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    work = os.path.abspath(args.work_dir)
    src = os.path.join(work, "src")
    llm = os.path.join(work, "decoder-llm")
    dec = os.path.join(work, f"decoder-{args.variant}")
    vis = os.path.join(work, f"vision-{args.image_size}")
    bundle = os.path.join(work, "bundle")
    logs = os.path.join(work, "logs")
    for d in (work, logs, bundle):
        os.makedirs(d, exist_ok=True)

    short = args.model_id.rsplit("/", 1)[-1]
    name = args.name or (
        f"{short}.litertlm" if args.variant == "fp16" else f"{short}_decoder_int8.litertlm"
    )
    todo = STAGES if args.stage == "all" else [args.stage]
    py = args.python
    started = time.time()

    if "download" in todo:
        from huggingface_hub import snapshot_download

        print(f"### download {args.model_id} -> {src}", flush=True)
        snapshot_download(
            repo_id=args.model_id,
            revision=args.revision,
            local_dir=src,
            allow_patterns=[
                "*.json", "*.py", "*.jinja", "*.model", "*.safetensors", "*.txt",
            ],
        )

    if "prep" in todo:
        print("### prep: ERNIE decoder -> standalone Llama", flush=True)
        run([py, os.path.join(HERE, "prep_decoder.py"), src, llm], os.path.join(logs, "prep.log"))

    if "decoder" in todo:
        print("### decoder: export EMBEDDER + PREFILL_DECODE", flush=True)
        run(
            [
                py, os.path.join(HERE, "export_decoder.py"), llm, dec,
                "--recipe", "WF16" if args.variant == "fp16" else "WI8",
                "--cache", str(args.cache), "--prefill", args.prefill,
            ],
            os.path.join(logs, "decoder.log"),
        )

    if "vision" in todo:
        print("### vision: static NaViT encoder + adapter", flush=True)
        run(
            [
                py, os.path.join(HERE, "convert_vision.py"), src, vis,
                "--image-size", str(args.image_size),
            ],
            os.path.join(logs, "vision.log"),
        )

    if "bundle" in todo:
        print("### bundle: assemble .litertlm", flush=True)
        run(
            [
                py, os.path.join(HERE, "build_bundle.py"),
                "--model-dir", src, "--decoder-dir", dec, "--vision-dir", vis,
                "--out-dir", bundle, "--name", name,
                "--image-size", str(args.image_size), "--cache", str(args.cache),
            ],
            os.path.join(logs, "bundle.log"),
        )

    out = os.path.join(bundle, name)
    report = {
        "model_id": args.model_id,
        "revision": args.revision,
        "variant": args.variant,
        "image_size": args.image_size,
        "cache": args.cache,
        "prefill": args.prefill,
        "stages": todo,
        "seconds": round(time.time() - started, 1),
        "bundle": out if os.path.exists(out) else None,
        "bundle_mb": round(os.path.getsize(out) / 1e6, 1) if os.path.exists(out) else None,
    }
    with open(os.path.join(work, "conversion_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("CONVERSION_REPORT " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
