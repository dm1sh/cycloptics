"""Extract PaddleOCR-VL's ERNIE-4.5-0.3B decoder as a standalone LlamaForCausalLM.

Adapted from john-rocky/hf-to-litertlm `paddleocr_work/prep_paddleocr_decoder.py`
(Apache-2.0). Works for 1.6 and 1.8: their configs agree on every dimension that
matters here (hidden 1024, intermediate 3072, 18 layers, 16 heads, kv 2,
head_dim 128, rope_theta 500000, vocab 103424) and their modeling code is
byte-identical.

The remote Ernie4_5Model is layout-identical to Llama: embed_tokens,
layers[i].self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj, input/post
layernorms, norm, untied lm_head; SiLU; RMSNorm; GQA kv=2; head_dim 128;
standard-neox RoPE. Its only non-Llama trait is M-RoPE (mrope_section 16/24/24),
but with the sequential positions the fast_vlm runtime supplies all three mrope
streams are equal, so mrope == plain 1D RoPE and a vanilla Llama export is exact
for the deployed contract. The text-only logits parity gate below proves it
rather than assuming it.

    python conversion/prep_decoder.py <model_dir> <out_dir>
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pocr_compat import load_pocr  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument(
        "--parity-tol",
        type=float,
        default=1e-3,
        help="max allowed |logits difference| between ERNIE and the Llama wrap",
    )
    ap.add_argument(
        "--save-dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"loading {args.model_dir} (fp32, cpu)...", flush=True)
    model = load_pocr(args.model_dir, dtype=torch.float32, attn_implementation="eager")
    src = model.config

    cfg = LlamaConfig(
        vocab_size=src.vocab_size,
        hidden_size=src.hidden_size,
        intermediate_size=src.intermediate_size,
        num_hidden_layers=src.num_hidden_layers,
        num_attention_heads=src.num_attention_heads,
        num_key_value_heads=src.num_key_value_heads,
        head_dim=src.head_dim,
        hidden_act="silu",
        max_position_embeddings=src.max_position_embeddings,
        rms_norm_eps=src.rms_norm_eps,
        rope_theta=float(src.rope_theta),
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
        pad_token_id=src.pad_token_id,
        eos_token_id=2,
        bos_token_id=1,
    )
    cfg.architectures = ["LlamaForCausalLM"]
    # Do NOT hand-set cfg.rope_parameters: overriding it flips the Llama rope
    # init onto a different path and logits drift ~0.6. With plain rope_theta
    # the wrap is bit-exact against the ERNIE decoder.

    lm = LlamaForCausalLM._from_config(cfg, attn_implementation="eager").eval()
    sd = {
        k: v
        for k, v in model.state_dict().items()
        if k.startswith("model.") or k.startswith("lm_head.")
    }
    missing, unexpected = lm.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "rotary_emb" not in k]
    unexpected = [k for k in unexpected if "rotary_emb" not in k]
    if missing:
        raise RuntimeError(f"missing keys: {missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected keys: {unexpected[:8]}")
    print("state_dict mapped 1:1", flush=True)

    # --- text-only parity: mrope(t=h=w) must equal plain 1D rope ---
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    ids = tok("User: List three prime numbers.\nAssistant:\n", return_tensors="pt").input_ids
    with torch.no_grad():
        ref = model(input_ids=ids, use_cache=False).logits.float()
        got = lm(input_ids=ids, use_cache=False).logits.float()
    maxdiff = float((ref - got).abs().max())
    top_match = bool((ref[0, -1].argmax() == got[0, -1].argmax()).item())
    print(f"text-only logits maxdiff={maxdiff:.6f} top1_match={top_match}", flush=True)
    if maxdiff >= args.parity_tol or not top_match:
        raise RuntimeError(
            f"decoder wrap parity failed (maxdiff={maxdiff}, top1_match={top_match})"
        )

    dtype = getattr(torch, args.save_dtype)
    print(f"saving standalone decoder ({args.save_dtype}) -> {args.out_dir}", flush=True)
    lm = lm.to(dtype)
    lm.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    # The bundle tokenizer is built from the SP model, so carry it over.
    spm = os.path.join(args.model_dir, "tokenizer.model")
    if os.path.exists(spm):
        shutil.copy(spm, os.path.join(args.out_dir, "tokenizer.model"))
    for extra in ("added_tokens.json", "chat_template.jinja"):
        p = os.path.join(args.model_dir, extra)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(args.out_dir, extra))
    print("PREP_DECODER_DONE", flush=True)


if __name__ == "__main__":
    main()
