"""Assemble the PaddleOCR-VL fast_vlm `.litertlm` bundle.

Adapted from john-rocky/hf-to-litertlm `paddleocr_work/build_paddleocr_bundle.py`
(Apache-2.0), with three changes that were needed to make it run at all on the
current toolchain:

1. **Builder API.** litert-lm-builder 0.19.x removed the `TfLiteModelType` enum
   that the upstream script uses. `add_tflite_model` now takes a wire string
   ("embedder", "prefill_decode", "vision_encoder", "vision_adapter"). This
   script tries the enum first and falls back to the string, so it works on both
   0.18.x and 0.19.x.
2. **Nothing about the vocabulary is hardcoded.** Upstream fixed VOCAB=103424
   and asserted the added-token ids. Here the vocab size comes from config.json
   and the added tokens from added_tokens.json, so a future revision that grows
   the vocabulary does not silently produce a bundle that cannot detokenize
   table output.
3. **The chat template is taken from the repo** when it ships one, instead of
   being reconstructed from a string constant.

The tokenizer fix is the important part and is kept verbatim in spirit: the SP
model in the repo does NOT contain the added tokens (<|IMAGE_START|>,
<|LOC_0|>..<|LOC_1000|>, <fcel> ...). They must be appended as USER_DEFINED
pieces at their exact ids and padded to vocab_size, or table and spotting output
detokenizes to garbage on device.

    python conversion/build_bundle.py --model-dir ... --decoder-dir ... \
        --vision-dir ... --out-dir ... --name PaddleOCR-VL-1.8.litertlm
"""

from __future__ import annotations

import argparse
import json
import os

import litert_lm_builder as litertlm_builder
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_lm_builder.runtime.proto import llm_model_type_pb2

IMG_TOKEN = "<|IMAGE_START|><image_soft_token><|IMAGE_END|>"

# Fallback only: used when the source repo ships no chat_template.jinja.
JINJA = (
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' -%}"
    "User: "
    "{%- if message.content is string -%}{{ message.content }}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'image' -%}" + IMG_TOKEN + "{%- endif -%}"
    "{%- endfor -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}{{ '\\n' }}"
    "{%- elif message.role == 'assistant' -%}"
    "Assistant:\\n"
    "{%- if message.content is string -%}{{ message.content }}"
    "{%- else -%}"
    "{%- for item in message.content -%}"
    "{%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}</s>"
    "{%- elif message.role == 'system' -%}"
    "{%- if message.content is string -%}{{ message.content }}{{ '\\n' }}{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}Assistant:\\n{%- endif -%}"
)


def model_type(name: str):
    """Resolve a section type on either builder generation."""
    enum = getattr(litertlm_builder, "TfLiteModelType", None)
    if enum is not None and hasattr(enum, name.upper()):
        return getattr(enum, name.upper())
    return name.lower()


def fixed_spm(model_dir: str, dst: str, vocab: int) -> str:
    """repo tokenizer.model + added tokens at exact ids, padded to vocab."""
    from sentencepiece import sentencepiece_model_pb2 as spb

    mp = spb.ModelProto()
    with open(os.path.join(model_dir, "tokenizer.model"), "rb") as f:
        mp.ParseFromString(f.read())
    base_n = len(mp.pieces)
    added_path = os.path.join(model_dir, "added_tokens.json")
    by_id = {}
    if os.path.exists(added_path):
        with open(added_path) as f:
            by_id = {int(v): k for k, v in json.load(f).items()}
    if by_id and min(by_id) < base_n:
        raise RuntimeError(
            f"added-token ids overlap the SP pieces (min {min(by_id)} < {base_n})"
        )
    if vocab < base_n:
        raise RuntimeError(f"vocab_size {vocab} smaller than SP pieces {base_n}")
    while len(mp.pieces) < vocab:
        idx = len(mp.pieces)
        p = mp.pieces.add()
        if idx in by_id:
            p.piece = by_id[idx]
            p.score = 0.0
            p.type = spb.ModelProto.SentencePiece.USER_DEFINED
        else:
            p.piece = f"<unused_{idx}>"
            p.score = 0.0
            p.type = spb.ModelProto.SentencePiece.UNUSED
    with open(dst, "wb") as f:
        f.write(mp.SerializeToString())
    print(
        f"FIX_ADDED_TOKENS: SP {base_n} -> {len(mp.pieces)} pieces "
        f"({len(by_id)} added tokens at exact ids)",
        flush=True,
    )
    return dst


def find_tflite(d: str, *keywords: str) -> str:
    cands = [f for f in os.listdir(d) if f.endswith(".tflite")]
    for kw in keywords:
        for f in sorted(cands):
            if kw in f.lower():
                return os.path.join(d, f)
    raise FileNotFoundError(f"no tflite matching {keywords} in {d}: {cands}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="original HF repo snapshot")
    ap.add_argument("--decoder-dir", required=True)
    ap.add_argument("--vision-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="PaddleOCR-VL-1.8.litertlm")
    ap.add_argument("--image-size", type=int, default=560)
    ap.add_argument("--cache", type=int, default=4096)
    ap.add_argument("--vision-fp16", action="store_true", help="skip the int8 vision sections")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.model_dir, "config.json")) as f:
        cfg = json.load(f)
    vocab = int(cfg["vocab_size"])

    embedder = find_tflite(args.decoder_dir, "embedder_quantized", "embedder")
    prefill_decode = find_tflite(args.decoder_dir, "model_quantized", "prefill", "decode")
    if args.vision_fp16:
        vision_encoder = os.path.join(args.vision_dir, "vision_encoder.tflite")
        vision_adapter = os.path.join(args.vision_dir, "vision_adapter.tflite")
    else:
        ve8 = os.path.join(args.vision_dir, "vision_encoder_int8.tflite")
        va8 = os.path.join(args.vision_dir, "vision_adapter_int8.tflite")
        vision_encoder = ve8 if os.path.exists(ve8) else os.path.join(args.vision_dir, "vision_encoder.tflite")
        vision_adapter = va8 if os.path.exists(va8) else os.path.join(args.vision_dir, "vision_adapter.tflite")

    sp_path = fixed_spm(args.model_dir, os.path.join(args.out_dir, "tokenizer.spiece"), vocab)
    print("sections:", embedder, prefill_decode, vision_encoder, vision_adapter, flush=True)

    md = llm_metadata_pb2.LlmMetadata()
    md.max_num_tokens = args.cache
    md.start_token.token_str = "<|begin_of_sentence|>"
    md.prompt_templates.user.prefix = "User: "
    md.prompt_templates.user.suffix = "\n"
    md.prompt_templates.model.prefix = "Assistant:\n"
    md.prompt_templates.model.suffix = "</s>"
    md.prompt_templates.system.prefix = ""
    md.prompt_templates.system.suffix = "\n"

    jinja_src = os.path.join(args.model_dir, "chat_template.jinja")
    if os.path.exists(jinja_src):
        with open(jinja_src) as f:
            template = f.read()
        # The runtime splits the rendered prompt on the literal soft token; the
        # repo template uses the placeholder name instead.
        template = template.replace("<|IMAGE_PLACEHOLDER|>", "<image_soft_token>")
        print("chat template: taken from the repo", flush=True)
    else:
        template = JINJA
        print("chat template: built-in fallback", flush=True)
    md.jinja_prompt_template = template

    md.llm_model_type.CopyFrom(
        llm_model_type_pb2.LlmModelType(fast_vlm=llm_model_type_pb2.FastVlm())
    )
    md.llm_model_type.fast_vlm.image_tensor_height = args.image_size
    md.llm_model_type.fast_vlm.image_tensor_width = args.image_size
    md.stop_tokens.add().token_str = "</s>"
    md_path = os.path.join(args.out_dir, "paddleocr_llm_metadata.pb")
    with open(md_path, "wb") as f:
        f.write(md.SerializeToString())

    b = litertlm_builder.LitertLmFileBuilder()
    b.add_system_metadata(
        litertlm_builder.Metadata(key="Authors", value="", dtype=litertlm_builder.DType.STRING)
    )
    b.add_llm_metadata(md_path)
    b.add_sentencepiece_tokenizer(sp_path)
    b.add_tflite_model(embedder, model_type("embedder"))
    b.add_tflite_model(prefill_decode, model_type("prefill_decode"))
    b.add_tflite_model(vision_encoder, model_type("vision_encoder"))
    b.add_tflite_model(vision_adapter, model_type("vision_adapter"))

    out_path = os.path.join(args.out_dir, args.name)
    with open(out_path, "wb") as f:
        b.build(f)
    print("BUNDLE_DONE", out_path, round(os.path.getsize(out_path) / 1e6, 1), "MB", flush=True)


if __name__ == "__main__":
    main()
