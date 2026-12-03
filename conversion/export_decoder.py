"""Export the standalone Llama decoder to the fast_vlm EMBEDDER + PREFILL_DECODE.

Adapted from john-rocky/hf-to-litertlm `scripts/export_internvl_decoder.py`
(Apache-2.0), reduced to the two recipes PaddleOCR-VL actually ships with.

Contract (matches the published 1.6 bundles):
  EMBEDDER       : token_ids [1,1] -> [1,1,1024]        (single_token_embedder)
  PREFILL_DECODE : embeddings [1,1,1024] + KV -> logits + KV  (externalize_embedder)

Recipe choice is not cosmetic. From the upstream ship script for 1.6:
"fp16 weights (WF16) -- int4/int8 corrupt transcription on a 0.36B decoder and
the int8+FLOAT-compute graph deadlocks the runtime." So:

  * WF16 (default) is the proven path and what PaddleOCR-VL-1.6.litertlm uses.
  * WI8 (opt-in) is int8 weights with INTEGER compute. The later published
    `_decoder_int8` file is int8, but it was produced by a separate section swap
    and has no teacher-forced parity check upstream. Treat it as experimental:
    the workflow gates it on the runtime smoke test rather than trusting it.

    python conversion/export_decoder.py <llm_dir> <out_dir> --recipe WF16
"""

from __future__ import annotations

import argparse
import copy
import os

# Import the recipe lib before any model submodule, as upstream does.
import ai_edge_quantizer.recipe as _aqr


def _register_recipes() -> None:
    """Register WF16 / WI8 on the installed ai_edge_quantizer.

    These are weight-only recipes built from dynamic_wi8_afp32's rule shape, so
    they track the installed quantizer's schema instead of hardcoding a dict
    that a version bump could invalidate.
    """
    base = _aqr.dynamic_wi8_afp32()[0]

    f16 = copy.deepcopy(base)
    f16["algorithm_key"] = "float_casting"
    f16["op_config"]["weight_tensor_config"] = {
        "num_bits": 16,
        "symmetric": True,
        "granularity": "TENSORWISE",
        "dtype": "FLOAT",
    }
    f16["op_config"]["compute_precision"] = "FLOAT"
    f16["op_config"]["explicit_dequantize"] = False
    _aqr.WF16 = lambda: [f16]

    i8 = copy.deepcopy(base)
    i8["op_config"]["weight_tensor_config"]["num_bits"] = 8
    _aqr.WI8 = lambda: [i8]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("llm_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--recipe", default="WF16", choices=["WF16", "WI8"])
    ap.add_argument("--cache", type=int, default=4096)
    ap.add_argument("--prefill", default="128,512,1024")
    args = ap.parse_args()

    _register_recipes()
    from litert_torch.generative.export_hf.export import export

    os.makedirs(args.out_dir, exist_ok=True)
    prefill = [int(x) for x in args.prefill.split(",") if x.strip()]
    print(
        f"exporting decoder recipe={args.recipe} cache={args.cache} prefill={prefill}",
        flush=True,
    )
    export(
        model=args.llm_dir,
        output_dir=args.out_dir,
        quantization_recipe=args.recipe,
        externalize_embedder=True,
        single_token_embedder=True,
        cache_length=args.cache,
        prefill_lengths=prefill,
        # Keep the raw tflites: the fast_vlm bundle is assembled by hand, because
        # the vision sections and the PaddleOCR tokenizer fix are not something
        # the generic bundler knows about.
        bundle_litert_lm=False,
        keep_temporary_files=True,
        use_jinja_template=False,
        trust_remote_code=True,
    )
    tflites = sorted(f for f in os.listdir(args.out_dir) if f.endswith(".tflite"))
    print("DECODER_EXPORT_DONE", flush=True)
    print("tflites:", tflites, flush=True)
    if not any("embedder" in f for f in tflites):
        raise SystemExit("no embedder tflite produced")
    if not any("model" in f or "prefill" in f for f in tflites):
        raise SystemExit("no prefill/decode tflite produced")


if __name__ == "__main__":
    main()
