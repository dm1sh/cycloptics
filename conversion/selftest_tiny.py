"""Exercise the whole conversion pipeline on a tiny random-weight model.

The real PaddleOCR-VL is ~0.9B parameters and the parity gates load it in fp32,
so a full conversion needs about 8 GB of RAM. This builds a model with the SAME
remote code, the SAME tokenizer and the SAME architecture wiring, but 2 layers
and a 64-wide hidden size, and runs every stage on it. That validates the parts
that actually break in practice -- the transformers shims, the ERNIE->Llama
state-dict mapping, the vision rope revival, the static NaViT export, the
2x2 merge, the added-token tokenizer fix, the builder's section-type API and the
runtime's ability to load the result -- without needing the weights.

It does NOT validate transcription quality. Random weights produce gibberish;
the assertions here are about shapes, parity and plumbing only.

    python conversion/selftest_tiny.py --work-dir .cache/tiny
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE_FILES = [
    "modeling_paddleocr_vl.py",
    "configuration_paddleocr_vl.py",
    "image_processing_paddleocr_vl.py",
    "processing_paddleocr_vl.py",
]
TOKENIZER_FILES = [
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "generation_config.json",
]


def build_tiny_src(model_id: str, src: str, image_size: int) -> None:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file
    import torch

    os.makedirs(src, exist_ok=True)
    for name in REMOTE_FILES + TOKENIZER_FILES:
        try:
            p = hf_hub_download(model_id, name)
        except Exception as e:  # noqa: BLE001
            print(f"  (skip {name}: {type(e).__name__})")
            continue
        dst = os.path.join(src, name)
        # HF's cache files are read-only and shutil.copy carries the mode over,
        # which makes a second run fail to overwrite them. Copy content only.
        if os.path.exists(dst):
            os.chmod(dst, 0o644)
            os.remove(dst)
        shutil.copyfile(p, dst)
        os.chmod(dst, 0o644)

    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump({}, f)  # replaced below once the real vocab is known

    # Keep the real vocabulary so the added-token fix is exercised at the real
    # ids; shrink only the widths and depths.
    real_cfg = json.load(open(hf_hub_download(model_id, "config.json")))
    vocab = int(real_cfg["vocab_size"])
    hidden = 64
    grid = image_size // 14
    cfg = dict(real_cfg)
    cfg.update(
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        # Keep the real head_dim: mrope_section is [16,24,24] and must sum to
        # head_dim/2, so shrinking it would break the rope path we want to test.
        head_dim=128,
        vocab_size=vocab,
        torch_dtype="float32",
    )
    cfg["vision_config"] = dict(real_cfg["vision_config"])
    cfg["vision_config"].update(
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=image_size,
        patch_size=14,
        spatial_merge_size=2,
        torch_dtype="float32",
    )
    cfg.pop("auto_map", None)
    cfg["auto_map"] = real_cfg["auto_map"]
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    sys.path.insert(0, HERE)
    from pocr_compat import install_shims
    from transformers import AutoConfig, AutoModelForCausalLM

    print(f"instantiating tiny model (hidden {hidden}, 2 layers, grid {grid}x{grid})...", flush=True)
    install_shims(src)
    conf = AutoConfig.from_pretrained(src, trust_remote_code=True)
    # from_config, not from_pretrained: the weights do not exist yet -- creating
    # them is the whole point of this fixture.
    model = AutoModelForCausalLM.from_config(conf, trust_remote_code=True).eval()
    sd = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(src, "model.safetensors"))
    n = sum(v.numel() for v in sd.values())
    print(f"tiny weights: {n/1e6:.1f}M params -> {src}", flush=True)
    del model, sd


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()
    for line in tail[-25:]:
        print("  " + line)
    if p.returncode != 0:
        raise SystemExit(f"FAILED (exit {p.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="PaddlePaddle/PaddleOCR-VL-1.8")
    ap.add_argument("--work-dir", required=True)
    # 560 is the deployed grid. Smaller inputs get smart-resized away from it by
    # the image processor (min_pixels), which breaks the static-grid assertion.
    ap.add_argument("--image-size", type=int, default=560, help="multiple of 28")
    ap.add_argument("--skip-runtime", action="store_true")
    args = ap.parse_args()

    # The image alone costs (IMG/14)^2/4 soft tokens -- 400 at 560 -- so a cache
    # smaller than that plus the prompt makes the runtime reject the input with
    # "Input token ids are too long". Size it from the grid, not a constant.
    n_tok = (args.image_size // 14) ** 2 // 4
    cache = max(1024, n_tok + 512)
    work = os.path.abspath(args.work_dir)
    src = os.path.join(work, "src")
    llm = os.path.join(work, "llm")
    dec = os.path.join(work, "dec")
    vis = os.path.join(work, "vis")
    bundle = os.path.join(work, "bundle")
    os.makedirs(work, exist_ok=True)
    py = sys.executable

    build_tiny_src(args.model_id, src, args.image_size)
    run([py, os.path.join(HERE, "prep_decoder.py"), src, llm])
    run([py, os.path.join(HERE, "convert_vision.py"), src, vis, "--image-size", str(args.image_size)])
    run([
        py, os.path.join(HERE, "export_decoder.py"), llm, dec,
        "--recipe", "WF16", "--cache", str(cache), "--prefill", "64",
    ])
    run([
        py, os.path.join(HERE, "build_bundle.py"),
        "--model-dir", src, "--decoder-dir", dec, "--vision-dir", vis,
        "--out-dir", bundle, "--name", "tiny.litertlm",
        "--image-size", str(args.image_size), "--cache", str(cache),
    ])

    out = os.path.join(bundle, "tiny.litertlm")
    size = os.path.getsize(out)
    print(f"\nSELFTEST_BUNDLE {out} {size/1e6:.1f} MB", flush=True)

    # Inspect the sections: this is what proves the builder wrote a fast_vlm
    # bundle with all four model sections and the fixed tokenizer.
    import io

    import litert_lm_builder as b

    buf = io.StringIO()
    b.peek_litertlm_file(out, None, buf)
    sections = buf.getvalue()
    print(sections, flush=True)
    with open(os.path.join(work, "sections.txt"), "w") as f:
        f.write(sections)
    for want in ("VISION_ENCODER", "VISION_ADAPTER", "EMBEDDER", "PREFILL_DECODE"):
        if want.lower() not in sections.lower():
            raise SystemExit(f"bundle is missing the {want} section")

    if not args.skip_runtime:
        docs = os.path.join(work, "docs")
        run([py, os.path.join(HERE, "make_test_docs.py"), docs])
        run([
            "litert-lm", "run", out,
            "--attachment", os.path.join(docs, "para.png"),
            "--prompt", "OCR:",
        ])
    print("SELFTEST_DONE", flush=True)


if __name__ == "__main__":
    main()
