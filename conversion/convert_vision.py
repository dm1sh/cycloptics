"""Export PaddleOCR-VL's vision path as TWO tflites for the fast_vlm contract.

Adapted from john-rocky/hf-to-litertlm
`paddleocr_work/convert_paddleocr_vision.py` (Apache-2.0). Unchanged in
substance for 1.8: the vision config is identical to 1.6 (hidden 1152, 27 layers,
patch 14, spatial_merge_size 2) and the modeling code is byte-identical.

  VISION_ENCODER: image NHWC [1,IMG,IMG,3] in [0,1] -> features [1,N,1152]
  VISION_ADAPTER: features [1,N,1152]               -> embeddings [1,N/4,1024]

Why a static rewrite is needed at all: the encoder is dynamic-resolution NaViT
(packed patches, interpolated position embeddings, 2D rotary over h/w ids) and
does not torch.export. The LM calls the tower with full attention
(window_size=-1), so the static graph is:

  - whole-image patch Conv2d(k14,s14) + raster flatten. The processor packs
    patches in PURE RASTER order (no Qwen2-VL merge interleave), so no gather is
    needed.
  - precomputed bilinear-interpolated learned position embedding for the grid.
  - precomputed 2D rope cos/sin for the fixed grid.
  - mean/std 0.5 baked in: the runtime feeds [0,1], the graph does 2x-1.
  - the projector's 2x2 spatial merge done GPU-safe with 4 strided slices and a
    concat (every tensor <=4D) instead of the literal 6D rearrange.

IMG must be a multiple of 28 (patch 14 x merge 2). 560 -> grid 40x40 -> 1600
patches -> 400 soft tokens, which is what the published 1.6 bundles use.

    python conversion/convert_vision.py <model_dir> <out_dir> --image-size 560
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import litert_torch  # noqa: F401  (must import before transformers submodules)
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pocr_compat import load_pocr, revive_vision_rope  # noqa: E402


def op_hist(path):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=path)
    it.allocate_tensors()
    h = {}
    for d in it._get_ops_details():
        h[d["op_name"]] = h.get(d["op_name"], 0) + 1
    return {
        "n": len(h),
        "flex": sorted(k for k in h if k.upper().startswith("FLEX")),
        "custom": sorted(k for k in h if "CUSTOM" in k.upper()),
    }


def tfl_run(path, x):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=path)
    it.allocate_tensors()
    d = it.get_input_details()[0]
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    it.set_tensor(d["index"], arr.astype(d["dtype"]))
    it.invoke()
    o = it.get_output_details()[0]
    return it.get_tensor(o["index"])


def quantize_int8(src, dst):
    from ai_edge_quantizer import quantizer
    import ai_edge_quantizer.recipe as r

    q = quantizer.Quantizer(src, r.dynamic_wi8_afp32())
    # overwrite=True so a resumed run (--stage vision) does not die on the
    # artefacts of the previous attempt.
    q.quantize().export_model(dst, overwrite=True)
    return round(os.path.getsize(dst) / 1e6, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--image-size", type=int, default=560)
    ap.add_argument("--min-corr", type=float, default=0.999)
    ap.add_argument("--skip-int8", action="store_true")
    args = ap.parse_args()

    img_size = args.image_size
    if img_size % 28 != 0:
        raise SystemExit("--image-size must be a multiple of 28 (patch14 x merge2)")
    grid = img_size // 14
    n_patch = grid * grid
    n_tok = n_patch // 4
    os.makedirs(args.out_dir, exist_ok=True)

    res = {"ok": False, "stage": "load", "img": img_size, "grid": grid, "n_tok": n_tok}
    try:
        model = load_pocr(args.model_dir, dtype=torch.float32, attn_implementation="eager")
        processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
        vt = model.visual.vision_model
        emb = vt.embeddings
        enc = vt.encoder
        projector = model.mlp_AR
        model.visual.config._attn_implementation = "eager"

        res["rope_inv_freq_sum"] = revive_vision_rope(model)

        res["stage"] = "precompute"
        with torch.no_grad():
            pe = emb.interpolate_pos_encoding(
                torch.zeros(1, 1, emb.embed_dim), grid, grid, is_after_patchify=True
            )
            pid = torch.arange(n_patch)
            pids = torch.stack([pid // grid, pid % grid], dim=-1)
            freqs = enc.rotary_pos_emb(grid)
            rope = freqs[pids].flatten(1).repeat(1, 2)
            rope_cos, rope_sin = rope.cos(), rope.sin()

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = emb.patch_embedding
                self.layers = enc.layers
                self.post_ln = vt.post_layernorm
                self.register_buffer("pe", pe, persistent=False)
                self.register_buffer("cos", rope_cos, persistent=False)
                self.register_buffer("sin", rope_sin, persistent=False)
                self.register_buffer(
                    "cu", torch.tensor([0, n_patch], dtype=torch.int32), persistent=False
                )

            def forward(self, images):  # [1,IMG,IMG,3] in [0,1]
                x = images * 2.0 - 1.0
                x = x.permute(0, 3, 1, 2)
                p = self.patch(x)
                h = p.flatten(2).transpose(1, 2)  # raster order
                h = h + self.pe
                for layer in self.layers:
                    h = layer(
                        h,
                        None,
                        output_attentions=False,
                        cu_seqlens=self.cu,
                        rope_emb=(self.cos, self.sin),
                    )[0]
                return self.post_ln(h)

        class Adapter(torch.nn.Module):
            """LN -> GPU-safe 2x2 merge (4 strided slices, <=4D) -> MLP."""

            def __init__(self):
                super().__init__()
                self.pre_norm = projector.pre_norm
                self.linear_1 = projector.linear_1
                self.act = projector.act
                self.linear_2 = projector.linear_2

            def forward(self, features):
                f = self.pre_norm(features)
                f = f.reshape(1, grid, grid, -1)
                m = torch.cat(
                    [
                        f[:, 0::2, 0::2, :],
                        f[:, 0::2, 1::2, :],
                        f[:, 1::2, 0::2, :],
                        f[:, 1::2, 1::2, :],
                    ],
                    dim=-1,
                )
                m = m.reshape(1, n_tok, -1)
                h = self.linear_1(m)
                h = self.act(h)
                return self.linear_2(h)

        enc_m = Encoder().eval()
        adp_m = Adapter().eval()

        # --- reference: the model's OWN vision path on the same input ---
        res["stage"] = "reference"
        torch.manual_seed(0)
        img_u8 = (torch.rand(img_size, img_size, 3) * 255).round().clamp(0, 255).to(torch.uint8)
        pil = Image.fromarray(img_u8.numpy(), mode="RGB")
        ip = processor.image_processor
        out_pp = ip(images=[pil], return_tensors="pt")
        pv, grid_thw = out_pp["pixel_values"], out_pp["image_grid_thw"]
        if list(grid_thw[0]) != [1, grid, grid]:
            raise RuntimeError(f"processor grid {grid_thw} != static {grid}x{grid}")
        img01 = (img_u8.float() / 255.0).unsqueeze(0)

        with torch.no_grad():
            vision_outputs = model.visual(
                pixel_values=pv.unsqueeze(0),
                image_grid_thw=[(1, grid, grid)],
                position_ids=torch.arange(n_patch) % n_patch,
                vision_return_embed_list=True,
                interpolate_pos_encoding=True,
                sample_indices=torch.zeros(n_patch, dtype=torch.int64),
                cu_seqlens=torch.tensor([0, n_patch], dtype=torch.int32),
                return_pooler_output=False,
                use_rope=True,
                window_size=-1,
            )
            feat_ref_list = vision_outputs.last_hidden_state
            emb_ref = torch.cat(projector(feat_ref_list, [(1, grid, grid)]), dim=0)

            res["stage"] = "eager"
            feat = enc_m(img01)
            emb_out = adp_m(feat).squeeze(0)

        feat_ref = (
            feat_ref_list[0]
            if isinstance(feat_ref_list, (list, tuple))
            else feat_ref_list.squeeze(0)
        )
        res["enc_eager_corr"] = float(
            np.corrcoef(feat.flatten().numpy(), feat_ref.flatten().numpy())[0, 1]
        )
        res["adp_eager_corr"] = float(
            np.corrcoef(emb_out.flatten().numpy(), emb_ref.flatten().numpy())[0, 1]
        )
        print("eager enc corr", res["enc_eager_corr"], flush=True)
        print("eager adp corr", res["adp_eager_corr"], flush=True)
        for key in ("enc_eager_corr", "adp_eager_corr"):
            if res[key] < args.min_corr:
                raise RuntimeError(f"{key}={res[key]} below {args.min_corr}")

        enc_path = os.path.join(args.out_dir, "vision_encoder.tflite")
        adp_path = os.path.join(args.out_dir, "vision_adapter.tflite")
        res["stage"] = "convert-encoder"
        litert_torch.convert(enc_m, (img01,)).export(enc_path)
        res["stage"] = "convert-adapter"
        litert_torch.convert(adp_m, (feat,)).export(adp_path)

        res["stage"] = "parity"
        enc_tfl = tfl_run(enc_path, img01)
        adp_tfl = tfl_run(adp_path, torch.from_numpy(enc_tfl))
        ref = emb_ref.numpy().astype("float64").reshape(-1)
        got = adp_tfl.astype("float64").reshape(-1)
        res["enc_ops"] = op_hist(enc_path)
        res["adp_ops"] = op_hist(adp_path)
        res["end2end_corr"] = float(np.corrcoef(got, ref)[0, 1])
        res["end2end_maxdiff"] = float(np.max(np.abs(got - ref)))
        res["enc_mb"] = round(os.path.getsize(enc_path) / 1e6, 1)
        res["adp_mb"] = round(os.path.getsize(adp_path) / 1e6, 1)
        print("end2end corr", res["end2end_corr"], flush=True)
        if res["end2end_corr"] < args.min_corr:
            raise RuntimeError(f"end2end_corr={res['end2end_corr']} below {args.min_corr}")
        for key in ("enc_ops", "adp_ops"):
            if res[key]["flex"] or res[key]["custom"]:
                raise RuntimeError(f"{key} needs Flex/custom ops: {res[key]}")

        if not args.skip_int8:
            res["stage"] = "quantize-int8"
            res["enc_int8_mb"] = quantize_int8(
                enc_path, os.path.join(args.out_dir, "vision_encoder_int8.tflite")
            )
            res["adp_int8_mb"] = quantize_int8(
                adp_path, os.path.join(args.out_dir, "vision_adapter_int8.tflite")
            )
            e8 = tfl_run(os.path.join(args.out_dir, "vision_encoder_int8.tflite"), img01)
            a8 = tfl_run(
                os.path.join(args.out_dir, "vision_adapter_int8.tflite"),
                torch.from_numpy(e8),
            )
            res["end2end_int8_corr"] = float(
                np.corrcoef(a8.astype("float64").reshape(-1), ref)[0, 1]
            )
            print("int8 end2end corr", res["end2end_int8_corr"], flush=True)

        res["ok"] = True
        res["stage"] = "done"
    except BaseException as e:  # noqa: BLE001
        res["error_type"] = type(e).__name__
        res["error_head"] = (str(e).strip().splitlines() or ["?"])[0][:500]
        with open(os.path.join(args.out_dir, "vision_trace.txt"), "w") as f:
            f.write(traceback.format_exc())
        print("ERROR", res["error_type"], res["error_head"], flush=True)

    with open(os.path.join(args.out_dir, "vision_result.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("RESULT " + json.dumps({k: v for k, v in res.items() if k not in ("enc_ops", "adp_ops")}))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
