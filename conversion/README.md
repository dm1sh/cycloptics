# Converting PaddleOCR-VL to LiteRT-LM

This directory converts `PaddlePaddle/PaddleOCR-VL-1.8` into a single
`.litertlm` bundle that both `litert-lm run` and Cycloptics can load, and it
decodes the matching `PP-DocLayoutV4` layout export.

It is a reimplementation of the pipeline in
[john-rocky/hf-to-litertlm](https://github.com/john-rocky/hf-to-litertlm)
(`paddleocr_work/` and `scripts/ship_paddleocr_vl.sh`, Apache-2.0), which is how
the published `litert-community/PaddleOCR-VL-1.6` bundle was built. The 1.8
modeling code is byte-identical to 1.6 — the release changed weights and
training, not architecture — so the same recipe applies. Attribution is in each
file's docstring.

Nothing here downloads weights into the repository. Pass a `--work-dir` under
`.cache/`, which is gitignored.

## Running it

The full conversion needs **at least 8 GB of RAM**: the parity gates load the
0.9B model in fp32 to compare logits before and after the decoder rewrite. Use
the workflow, which runs on a GitHub runner:

**Actions → Convert model → Run workflow.** It is `workflow_dispatch` only, so it
never runs on a push, and it publishes the result to a GitHub Release tagged
`model-…` (deliberately not `v…`, which would trigger an APK build).

Locally, for a single stage:

```bash
python -m venv .cache/venv && . .cache/venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    -r conversion/requirements.txt

python conversion/convert.py \
    --work-dir .cache/v18 --variant fp16 --image-size 560 --cache 4096
```

`--stage download|prep|decoder|vision|bundle` resumes one stage; each writes its
own log under `<work-dir>/logs/` and a JSON report next to its output, so a
failure does not discard the previous stages.

### The pins are load-bearing

`requirements.txt` pins versions that were each hit as a real failure:

| Pin | Without it |
| --- | --- |
| `torch==2.13.0+cpu` from the CPU index | pip pulls ~1.5 GB of CUDA wheels and fills the disk |
| `jax==0.11.2`, `jaxlib==0.11.2` | jax 0.12 emits `vhlo.fma_v1`, which litert-converter 0.4.0 cannot legalize to plugin 1.19.0; the encoder export dies |
| `torchvision` | `AutoImageProcessor` refuses to load |
| `einops` | the remote modeling file imports it before any shim can run |

## What the five stages do

**1. `prep_decoder.py` — ERNIE → Llama.** The decoder is a 0.36B ERNIE-4.5 whose
state dict maps 1:1 onto `LlamaForCausalLM`. The M-RoPE sections `[16, 24, 24]`
collapse to ordinary 1-D rope under sequential text positions, so the rewrite is
exact. The gate is **logits maxdiff < 1e-3 and top-1 agreement**; on the test
fixture it is 0.000000. Saves bf16 plus `tokenizer.model`.

Two traps: never hand-set `rope_parameters` on the Llama config (logits drift by
~0.6), and load with `strict=False` ignoring the rotary buffers, which Llama
recomputes.

**2. `export_decoder.py` — EMBEDDER + PREFILL_DECODE.** Registers two recipes on
`ai_edge_quantizer` and calls litert-torch's `export` with
`externalize_embedder=True`, `single_token_embedder=True`,
`bundle_litert_lm=False`, `keep_temporary_files=True`.

- **WF16** (fp16 weights, `float_casting`, TENSORWISE, FLOAT compute) is what
  ships. It runs on the GPU.
- **WI8** is opt-in and experimental. Upstream reports that low-bit
  quantization of this decoder corrupts transcription even though the file
  loads, and that int8 weights with FLOAT compute deadlock the runtime. The
  workflow marks an int8 release as a pre-release and gates it on the runtime
  smoke test.

**3. `convert_vision.py` — static NaViT.** The dynamic-shape SigLIP tower is
rewritten for one fixed grid (560×560 → 40×40 patches → 1600 tokens → 400 after
the 2×2 merge): a `Conv2d(3, 1152, k=14, s=14)` in raster order, precomputed
interpolated position embeddings and 2-D rope, and full attention
(`window_size=-1`, `cu_seqlens=[0, N]`). The adapter is pre-norm → 2×2 merge via
four strided slices and a concat → `Linear(4608, 4608)` → GELU →
`Linear(4608, 1024)`.

Input is `[1,560,560,3]` in `[0,1]`; the graph does the `2x−1` itself.

`enc.rotary_pos_emb.rope_init()` **must** be called: meta-device init leaves
`inv_freq` zeroed, which silently produces a constant rotation. The script
asserts the sum is non-zero.

Gates: eager-vs-rewrite correlation, end-to-end correlation ≥ 0.999, and an op
audit that rejects any Flex or custom op. Measured on the real 1.8 conversion:
encoder eager 1.0, adapter eager 0.9999999999999998, end-to-end 0.99999999991
(maxdiff 2.8e-4), **zero Flex/custom ops**. The encoder is 1657 MB fp32 → 425 MB
int8; the adapter 104 MB → 26 MB.

**4. `build_bundle.py` — assemble.** Four sections plus metadata and tokenizer.
The important part is `fixed_spm()`: the released `tokenizer.model` stops at
100295 pieces, but the model's vocabulary is 103424. The **1019 added tokens**
(`<|IMAGE_START|>`, the OTSL table tokens, spotting boxes…) must be appended at
their exact ids as `USER_DEFINED`, with `UNUSED` padding to 103424. Without this,
table and spotting output detokenizes to garbage.

Metadata is `fast_vlm` with `image_tensor_height/width = 560`, start
`<|begin_of_sentence|>`, `"User: "` / `"Assistant:\n"`, stop `</s>`, and the
repo's own jinja template.

Builder 0.19.1 removed `TfLiteModelType`, so section types are passed as strings
(`"embedder"`, `"prefill_decode"`, `"vision_encoder"`, `"vision_adapter"`); the
script tries the enum first and falls back.

**5. `smoke_test.py` — run it.** A bundle that exists proves nothing. This runs
`litert-lm run` on the synthetic pages from `make_test_docs.py` and requires the
paragraph page to come back with the words it was drawn with. fp16 must pass;
int8 reports a warning and publishes as a pre-release.

Measured on the published 1.8 fp16 bundle (4-core CI runner, CPU):

| Image | Prompt | Time | Result |
| --- | --- | --- | --- |
| `para.png` | `OCR:` | 28.4 s | verbatim, all 4 markers and the figures |
| `table.png` | `Table Recognition:` | 13.1 s | correct OTSL (`<fcel>` / `<nl>`) |
| `formula.png` | `Formula Recognition:` | 11.3 s | `\[a2+b2=c2\]` |
| `page.png` | `OCR:` | 19.1 s | whole page in reading order, inline LaTeX |

The OTSL output is the real proof that `fixed_spm()` worked: those tokens live in
the added-token range, so a bundle with the stock tokenizer could not emit them.
The whole conversion takes about 4.5 minutes on that runner.

The prompts are task prefixes — `OCR:`, `Table Recognition:`,
`Formula Recognition:`, `Chart Recognition:`, `Text Spotting:`. A generic prompt
returns nothing.

## Testing without 8 GB of RAM

`selftest_tiny.py` builds a 2-layer, 64-wide random-weight model using the **real
1.8 remote code and the real tokenizer**, then runs all five stages and
`litert-lm run` on it. It proves the plumbing — shapes, section table, tokenizer
ids, runtime image path — in about 30 seconds and 1.5 GB.

```bash
python conversion/selftest_tiny.py --work-dir .cache/tiny --image-size 560
```

The output text is gibberish, because the weights are random. That is expected;
what matters is that tokens come out of an image at all. Keep `--image-size 560`:
the image processor smart-resizes smaller inputs away from the static grid.

## PP-DocLayoutV4

`layout_reference.py` transcribes PaddleX's `layout_analysis` post-process
(Apache-2.0) and is the authority the Kotlin port is tested against.

V4 is not V3 with a bigger number:

```
V3  [N,7]    class, score, x1, y1, x2, y2, order
V4  [N,10]   class, score, TL, TR, BR, BL          (a quad)
    [1,N]    int64 query index — NOT a permutation
    [1,N,N]  relative-order logits (antisymmetric)
    [1,N,N]  reading-order logits (diagonal masked to ~-1e4)
    [1,5]    roll°, quadrant confidence, shear°, keystone x, keystone y
```

There is no order column. The order is decoded from the two matrices: threshold
`roor > 0`, break each cycle by deleting its weakest edge, split into weakly
connected components, Kahn within each component choosing the highest Borda sum
from `sigmoid(rel)`, then order components by ascending mean vote. The query
index has **duplicates** — one query detected under several labels — so it cannot
be used as a sort key; duplicates share a rank.

Then quad NMS (0.6 same class, 0.98 cross class), then drop `image` boxes covering
more than 0.82 (landscape) or 0.93 (portrait) of the page unless that would drop
everything, then sort by rank.

Preprocessing is `interp: 2` (bicubic), `keep_ratio: false`, scale 1/255. Two
details matter: scale **before** resizing, and use bicubic, not the bilinear
`Bitmap.createScaledBitmap` gives you. Bilinear changes the decoded regions on 3
of the 4 reference pages.

`im_shape` must be the **resized** `[800, 800]`. Passing the original page size
shifts every box, because the graph applies `scale_factor` again.

### Regenerating the fixtures

```bash
python conversion/make_layout_fixtures.py \
    --onnx pp-doclayoutv4.onnx --images <dir> --out tests/fixtures/layout_v4
python conversion/make_preprocess_fixtures.py --out tests/fixtures/layout_preprocess
```

The decode fixtures are reduced to the queries that can pass a tested threshold
(610 KB instead of 3.3 MB); the generator asserts the reduction does not change
the result. The preprocessing fixtures hold Pillow's exact float-bicubic output.

Both are checked by `tests/layout_v4_check.kt` (1241 checks) and
`tests/layout_preprocess_check.kt` (16 checks) in CI.

`layout_jvm_e2e.kt` is a development tool, not a CI test: it runs the real ONNX
graph through the real ONNX Runtime and the shipped Kotlin analyzer on the JVM,
with a host stand-in for `Bitmap`. It needs the 137 MB model, which is never
committed.

```bash
kotlinc -cp onnxruntime.jar stubs.kt \
    app/src/main/java/org/cycloptics/app/engine/Layout{Analyzer,V4Decode,Preprocess,Selection}.kt \
    conversion/layout_jvm_e2e.kt -include-runtime -d e2e.jar
java -cp e2e.jar:onnxruntime.jar Layout_jvm_e2eKt model.onnx images/ reference/
```
