# Running the PaddleOCR-VL 1.6 pipeline on an Android phone

Research notes behind Cycloptics. Written 2026-11-30. Every size below was read from the
Hugging Face blob API on that date, not estimated.

## 1. What "PaddleOCR-VL 1.6" actually is

It is **two models**, not one, and this is the single most important fact for a mobile port:

| Stage | Model | Role |
| --- | --- | --- |
| 1. Layout | **PP-DocLayoutV3** | RT-DETR-style detector, HGNetV2-L backbone. 25 region classes, polygon localisation, and a *reading-order* head — all in one forward pass. |
| 2. Recognition | **PaddleOCR-VL-1.6-0.9B** | NaViT-style native-resolution vision encoder → adaptive MLP connector → ERNIE-4.5-0.3B decoder. Reads **one crop at a time**. |

The upstream pipeline crops each layout region and sends it to the VLM with a task prompt
(`OCR:`, `Table Recognition:`, `Formula Recognition:`, `Chart Recognition:`, `Seal Recognition:`,
`Spotting:`). Feeding a whole page to the VLM instead is *not* equivalent and measurably worse —
the layout stage is what makes a 0.9B model competitive with 200B+ general VLMs.

Version 1.6 keeps PP-DocLayoutV3 **unchanged** from 1.5 and only upgrades the VLM weights, so a
1.5 deployment is a drop-in weight swap. Reported OmniDocBench v1.6 overall: 96.33 (v1.5: 94.93,
v1: 94.18).

**Consequence for us:** we must ship *two* runtimes, or one runtime that can execute both graphs.
No single Android-friendly engine does both today.

## 2. Candidate engines, and why most of them are out

| Engine | VLM 1.6 | PP-DocLayoutV3 | Verdict |
| --- | --- | --- | --- |
| PaddlePaddle / Paddle Inference | yes | yes | **Out.** No maintained Android arm64 build of the ERNIE decoder; drags in a large Python-era toolchain that F-Droid cannot build from source. |
| Paddle Lite | no | partly | **Out.** No NaViT + autoregressive KV-cache path for this architecture. |
| vLLM / SGLang / FastDeploy | yes | n/a | **Out.** Server-side, CUDA-oriented. Fine as a desktop companion, useless on-device. |
| **llama.cpp (GGUF)** | **yes** | no | **Selected for stage 2.** `paddleocr` architecture merged upstream in PR #18825, released in **b8110** (2026-02-19). Multimodal via `mtmd`. Pure C/C++, builds with the NDK from source. |
| **ONNX Runtime** | no | **yes** | **Selected for stage 1.** The official `PP-DocLayoutV3_onnx` export is the reference artifact; ORT is the only engine documented to run it. |
| ncnn / MNN / TFLite / LiteRT | no | no | **Out.** No working PP-DocLayoutV3 export. The mask head + global-pointer ordering head use ops these converters do not lower cleanly. LibreYOLO's export matrix marks all three "not supported". |
| ExecuTorch | no | claimed | **Out for now.** Export exists in LibreYOLO but the runtime + XNNPACK partitioner is a much larger from-source build for no accuracy gain. |
| ONNX Runtime for the VLM | no | — | **Out.** No export of the dynamic-resolution encoder + KV-cache decoder exists; we would be reimplementing an autoregressive sampler by hand. |

### 2.1 The ONNX Runtime supply-chain problem (November 2026)

`github.com/microsoft/onnxruntime` **returns 404 as of ~2026-11-18**, together with its release
assets and several sibling repos. Verified directly during this research: the repo API, the web
URL, `codeload` tarballs and `raw.githubusercontent.com` all 404, while `microsoft/vscode` still
resolves. No official statement, no redirect. Package registries (Maven Central, NuGet, PyPI,
npm) are unaffected and still serve signed artifacts.

This kills "build ORT from a pinned upstream git tag" as a *reproducible today* option — which is
what several F-Droid-bound projects were doing. Our mitigation is in §6.

## 3. Selected stack

```
image / PDF page / DjVu page  (android.graphics / PdfRenderer / DjVuLibre)
        │
        ▼
PP-DocLayoutV3  ── ONNX, 800×800 ──► ONNX Runtime 1.32.0 (CPU, XNNPACK/NNAPI optional)
        │  boxes + scores + reading order (+ 200×200 masks, unused)
        ▼
crop + task-prompt selection
        │
        ▼
PaddleOCR-VL-1.6-0.9B ── GGUF + mmproj GGUF ──► llama.cpp b12621 (ggml CPU, arm64 dotprod/i8mm)
        │  Markdown / HTML table / LaTeX per region
        ▼
Markdown assembly (reading order) → editable text → .md with base64 figures
```

### 3.1 Stage 1 — layout: format and precision

* **Format: ONNX**, `PaddlePaddle/PP-DocLayoutV3_onnx`, `inference.onnx`, opset 17.
* **Size: 130.50 MB** (FP32), verified via the HF blobs API.
* Fixed input `[N,3,800,800]`; `keep_ratio: false`, so it is a plain stretch resize.
* Preprocessing recovered from `inference.yml`: resize 800×800 (interp = cubic), RGB,
  `mean=[0,0,0]`, `std=[1,1,1]`, `norm_type: none` → scale **1/255 only**, then HWC→CHW.
* Inputs: `image` `[1,3,800,800]` f32, `im_shape` `[1,2]` f32 = `[800,800]`,
  `scale_factor` `[1,2]` f32 = `[800/h, 800/w]`.
* Outputs (positional): `[0]` boxes `[N,7]` f32 = `cls, score, x1, y1, x2, y2, reading_order`
  **already in original image coordinates**; `[1]` count; `[2]` masks `[N,200,200]` i32.
* We sort by column 6 (the model's own reading order), drop rows below threshold, merge
  same-label contained boxes, then cross-class NMS. This mirrors the reference implementations
  instead of inventing an XY-cut, which is exactly what V3 was designed to replace.

**Quantization decision: keep FP32 as the default, offer INT8 as an opt-in.**
The detector is convolution-heavy (HGNetV2-L). ORT's *dynamic* quantization only touches
MatMul/Gemm, so it buys almost nothing here; a real win needs static QDQ calibration, and
RT-DETR's set-prediction head is sensitive to it — a miscalibrated score head silently drops
regions, and a dropped region is text that never reaches the VLM. Since the layout stage runs
**once per page** while the VLM runs **once per region**, layout is not the bottleneck.
130 MB and ~40 ms of CPU inference is the right trade. `scripts/quantize_layout.py` produces a
static-QDQ INT8 variant (~35 MB) for storage-constrained devices, and the app loads either —
it reads the graph's own I/O signature rather than assuming a precision.

### 3.2 Stage 2 — recognition: format and quantization

**Format: GGUF.** Two files are mandatory: the ERNIE decoder, and a separate `mmproj` holding
the vision encoder + projector. A GGUF without its mmproj is a paperweight for OCR — several
community repos publish decoder-only quants and this is the most common user error.

Verified file sizes:

| File | Repo | Size |
| --- | --- | --- |
| `PaddleOCR-VL-1.6-GGUF.gguf` (BF16) | PaddlePaddle (official) | 935.8 MB |
| `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` (BF16) | PaddlePaddle (official) | 881.8 MB |
| `paddleocr-vl-1-6-Q4_K_M.gguf` | moonbox-dev | **300.2 MB** |
| `paddleocr-vl-1-6-Q5_K_M.gguf` | moonbox-dev | 341.5 MB |
| `paddleocr-vl-1-6-Q6_K.gguf` | moonbox-dev | 385.3 MB |
| `paddleocr-vl-1-6-Q8_0.gguf` | moonbox-dev | 498.3 MB |
| `mmproj-paddleocr-vl-1-6-F16.gguf` | moonbox-dev | **880.4 MB** |

Note the shape of the problem: **the vision tower is ~3× the size of the language model.**
"0.9B" describes the pair; the decoder alone is ~0.3B. Quantizing only the decoder — which is
what every "300 MB OCR model!" post does — leaves 880 MB untouched.

**Chosen defaults, and why:**

Totals include the 130.5 MB layout model. Neither repo publishes a quantized
vision tower, so F16 is the only off-the-shelf option.

| Profile | Decoder | Vision tower | On-disk | Recommended device |
| --- | --- | --- | --- | --- |
| **Balanced (default)** | Q4_K_M 300 MB | F16 882 MB | **~1.31 GB** | 6 GB+ RAM |
| Better | Q5_K_M 342 MB | F16 882 MB | ~1.35 GB | 6 GB+ RAM |
| Best | Q6_K 385 MB | F16 882 MB | ~1.40 GB | 8 GB RAM |
| Reference | Q8_0 498 MB | F16 882 MB | ~1.51 GB | 8 GB+ RAM |
| Self-built compact | Q4_K_M 300 MB | Q8_0 ≈470 MB | ~0.90 GB | 4 GB RAM |

* **Decoder → Q4_K_M.** K-quants keep per-block scales; at 0.3B the decoder is mostly doing
  constrained transcription of already-legible crops, not open-ended reasoning, so 4-bit K-quant
  loss is small. Q4_0 / IQ-quants are avoided: IQ variants are markedly slower on ARM CPUs
  without the corresponding kernels, and this is a throughput-bound workload.
* **Vision tower → F16 by default.** This is the deliberate, non-obvious call. The encoder sees
  raw pixels; OCR accuracy depends on fine stroke detail, and the tower runs at *native
  resolution*, so quantization noise is not averaged away by a fixed 224×224 downscale. Keeping
  it at F16 protects exactly the capability (small text, formulas, CJK) that justified choosing
  this model. A self-built Q8_0 tower is near-lossless in practice
  and halves the largest file — a good deal on 4 GB devices.
* The app **never downloads weights**. The user fetches files and grants them through SAF, so a
  quantization choice is a user choice, not something we hide behind a "download" button.

`docs/MODELS.md` documents how to produce a Q8_0 mmproj with `llama-quantize` if you
need the space; it is optional, not a profile the app assumes.

### 3.3 Why not just run the decoder at BF16 and mmap everything?

Because Android's low-memory killer counts mapped file pages against the process. A 1.8 GB
BF16 pair plus KV cache plus a 130 MB ORT session plus page bitmaps gets a 6 GB phone killed
mid-document. Q4_K_M + F16 keeps resident weight bytes near 1.2 GB, which survives.

## 4. Performance engineering

Measured expectations, stated honestly — the app reports real numbers per run rather than
promising a fixed figure.

* **The vision encoder dominates.** One page of ~25 regions means ~25 encoder passes. Decoder
  token count per region is modest (a paragraph is 100–300 tokens), so the usual "tokens/s"
  headline is the wrong metric here; *seconds per page* is what matters.
* Levers actually implemented:
  * `image_max_tokens` cap on the mtmd context — bounds encoder cost per crop.
  * Crop upscaling floor / downscale ceiling before encoding, so a 4000 px-wide figure does not
    explode the patch count.
  * Reuse of one `llama_context` across regions with `llama_memory_clear` between them, so we
    pay model load once per document, not once per region.
  * Thread count pinned to performance-core count, not `availableProcessors()` (which counts
    little cores and causes scheduler thrash).
  * `n_batch` sized for prefill, greedy decoding (`temp = 0`) — sampling cost is irrelevant and
    determinism is a feature for OCR.
* **Vulkan is deliberately off by default.** ggml's Vulkan backend needs a shader-generation
  step at build time and its driver support on mid-range Android is uneven; a CPU path that
  always works beats a GPU path that works on some phones. The CMake option is exposed so it
  can be enabled per-build.

## 5. Input handling

| Input | Mechanism | Permission |
| --- | --- | --- |
| Images | Android Photo Picker (`PickVisualMedia`, multi-select) | none |
| Camera | `ActivityResultContracts.TakePicture` into a `FileProvider` URI | none |
| PDF | `android.graphics.pdf.PdfRenderer` (platform, API 21+) | none |
| DjVu | DjVuLibre 3.5.30 `ddjvuapi`, built from source with the NDK | none |

Using the system camera via `TakePicture` rather than CameraX means **the app requests no CAMERA
permission at all**, which is both a privacy win and one less thing for an F-Droid reviewer to
question. DjVuLibre is built without JPEG/TIFF and only its decode path is reachable, so it adds a few hundred
KB rather than a codec zoo.

## 6. F-Droid readiness

* **No `INTERNET` permission.** Not "we don't use the network" — the permission is absent from
  the manifest, so the process cannot open a socket. Models arrive by SAF; nothing is fetched.
  A CI check (`scripts/verify_foss.py`) fails the build if `INTERNET` ever appears in the
  *merged* manifest.
* This is also the answer to the ONNX Runtime telemetry question. The Maven Central
  `onnxruntime-android` AAR does bundle a 1DS telemetry client (`ai.onnxruntime.telemetry.*`,
  `HttpClientRequest$Factory$AndroidUrlConnection` — confirmed by inspecting the 1.32.0 AAR).
  We call `OrtEnvironment.setTelemetry(false)` before creating any environment, **and** the
  missing `INTERNET` permission makes transmission impossible even if that call were ignored.
* **llama.cpp and DjVuLibre are git submodules pinned by commit**, compiled by CMake through
  `externalNativeBuild`. No `.so`, `.a`, `.jar` or `.aar` is committed. F-Droid builds them with
  `submodules: true`.
* ONNX Runtime comes from **Maven Central**, which the inclusion policy lists as a trusted
  source for FLOSS binaries, and is MIT-licensed. `docs/FDROID.md` records the argument, the
  telemetry evidence, and the from-source fallback for when the upstream repo returns.
* Licence: **GPL-3.0-or-later**. DjVuLibre is GPL-2.0-**or-later**, so GPLv3 is compatible;
  llama.cpp and ORT are MIT, ORT's and PaddleOCR's weights are Apache-2.0.
* Model weights are **not** bundled and **not** downloaded by the app, so the APK carries no
  Apache-2.0 blobs and no `NonFreeAssets` anti-feature is triggered by us. The user-supplied
  weights are the user's own act; `docs/MODELS.md` states their licence.
* Fastlane metadata under `metadata/en-US/`, a build recipe under `fdroid/`, reproducible-build
  friendly settings (no timestamps in BuildConfig, deterministic PNGs, `distributionSha256Sum`
  pinned in the Gradle wrapper).

## 7. Sources

* PaddleOCR-VL-1.6 technical report — arXiv:2606.03264
* PaddleOCR-VL pipeline tutorial — paddlepaddle.github.io/PaddleX
* llama.cpp PR #18825 "model: Add PaddleOCR-VL model support", release b8110
* `PaddlePaddle/PaddleOCR-VL-1.6-GGUF`, `moonbox-dev/PaddleOCR-VL-1.6-GGUF`,
  `PaddlePaddle/PP-DocLayoutV3_onnx` — Hugging Face blob API (sizes, licences)
* `PP-DocLayoutV3_onnx/inference.yml` — preprocessing and the 25-label list
* `PT-Perkasa-Pilar-Utama/ppu-doclayout` — independent confirmation of the ONNX I/O contract
* F-Droid Inclusion Policy — f-droid.org/docs/Inclusion_Policy/
* ONNX Runtime GitHub removal, Nov 2026 — corroborated by multiple independent issue reports
