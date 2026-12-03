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

Version 1.6 kept PP-DocLayoutV3 **unchanged** from 1.5 and only upgraded the VLM weights, so a
1.5 deployment was a drop-in weight swap. Reported OmniDocBench v1.6 overall: 96.33 (v1.5: 94.93,
v1: 94.18).

**1.8 changes both stages.** The VLM's modeling code is byte-identical to 1.6 — same hidden sizes,
same layer counts, same vocabulary — so the conversion recipe carries over unchanged; only the
weights differ. The layout stage is new: **PP-DocLayoutV4** drops the mask branch, predicts a
**quad** per element, and replaces the single ordering head with dual relations (a successor matrix
and an antisymmetric relative-precedence matrix) that are decoded into a global reading order.
Reported OmniDocBench 97.44, wild-page 91.18 (1.6: 84.83), reading-order edit distance 0.0635
(1.6: 0.1345).

The practical consequence for this port: V4's `[N,10]` output has **no order column**. Reading the
seventh value as an order, the way V3 allows, silently produces nonsense. The order must be decoded
from the two `[N,N]` matrices, and the query-index vector that maps rows to matrix rows contains
**duplicates**, so it is not a permutation. `LayoutV4Decode` implements that decode and is checked
against PaddleX's own post-process; see [conversion/README.md](../conversion/README.md).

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

## 8. Why recognition looked like a hang (v1.0.2 -> v1.0.3)

Reported on a Pixel 9: after `No regions found — reading the whole page…` the app
span the CPU for over ten minutes and Cancel did nothing. Three independent
causes, all in our own configuration rather than upstream bugs.

### 8.1 Flash attention was silently off in the vision tower

`mtmd_context_params.flash_attn_type` defaults to `LLAMA_FLASH_ATTN_TYPE_AUTO`,
but AUTO is resolved to ENABLED **only inside `mtmd_subcontext::warmup()`**
(`tools/mtmd/mtmd-subcontext.cpp:179-213`). We had set `mcp.warmup = false` to save
startup time, so `flash_attn_type` stayed AUTO forever, and `build_attn()` tests
`== MTMD_FLASH_ATTN_TYPE_ENABLED` (`mtmd-graph.cpp:583`). The result was the
non-flash branch:

```
kq = ggml_mul_mat(k, q)            // [n_patches, n_patches, n_head] f32
kq = ggml_soft_max_ext(kq, ...)    // a second tensor of the same size
```

PaddleOCR-VL's ViT attends over **all** patches (`models/paddleocr.cpp` calls
`build_vit` with no windowing). At the logged 1484x644 page, `n_patches = 4876`
and `n_head = 16`, so `kq` alone is 4876² x 16 x 4 B ≈ **1.52 GB**, doubled by the
softmax output, per layer, 27 layers. That is both gigabytes of scratch and a
softmax over 380 M elements per layer.

Fix: `mcp.warmup = true`. PaddleOCR-VL pins its warmup to 28x28 patches
(`mtmd-model.cpp:1219`, "avoid OOM on warmup"), so it costs about a second and
probes the real backend, falling back cleanly if flash attention is unsupported.
Forcing ENABLED would skip that probe; AUTO plus warmup is the safer equivalent.

### 8.2 The native build had no `-march` at all

With `GGML_NATIVE=OFF`, `ggml/src/ggml-cpu/CMakeLists.txt:209-253` appends an
architecture flag **only** if `GGML_CPU_ARM_ARCH` or `GGML_CPU_ALL_VARIANTS` is
set. We set neither, so the NDK default (baseline `armv8-a`) applied and
`GGML_USE_DOTPROD` / `GGML_USE_FP16_VECTOR_ARITHMETIC` were never defined — every
fast kernel compiled out.

Fix: `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` for `arm64-v8a`, overridable with
`-Pcycloptics.armArch=…`. `GGML_CPU_ALL_VARIANTS` would give runtime dispatch but
requires `GGML_BACKEND_DL` and is mutually exclusive with `GGML_CPU_ARM_ARCH`
(`ggml/src/CMakeLists.txt:489-494`) — a packaging change we did not need.

Because that raises the instruction-set floor, `engine/CpuFeatures.kt` reads
`/proc/cpuinfo` (`asimddp`, `asimdhp`) and refuses with a sentence before any
native call, rather than letting an ARMv8.0 phone die with SIGILL. An unreadable
cpuinfo is treated as unknown, not unsupported. `llama_print_system_info()` is
logged at session creation so the active kernels are visible in logcat.

Threads stay at half the visible cores. On big.LITTLE, adding the little cores
makes ggml wait on stragglers; four big cores beat six mixed ones.

### 8.3 Cancel could not interrupt the encoder

`mtmd_context_params.progress_callback` is **model-loading only** — `mtmd.cpp:942`
forwards it to `model_params`, and the header says returning false aborts *model
loading*. It cannot stop an encode.

The real hook is `mtmd_context_params.cb_eval`, a
`ggml_backend_sched_eval_callback` forwarded to the scheduler at `mtmd.cpp:964`.

Its semantics are easy to get backwards, and getting them backwards is worse
than the original bug. In `ggml_backend_sched_compute_splits()`
(`ggml-backend.cpp:2258-2288`) the `ask=true` call means "do you need this node's
data?": every node we **decline** is batched into a single compute call, and every
node we **accept** forces a compute boundary plus a `ggml_backend_synchronize`.
Only the `ask=false` call can abort, by returning false.

So accepting every node — the obvious reading of "return true to continue" —
serialises the 927-node vision graph into 927 synchronised single-node computes.
Declining every node is fast but gives no cancellation point at all, because the
whole scan happens before any compute.

We accept only every 16th node, and immediately when a stop is pending. That is
58 compute calls for the logged graph instead of 927, and cancellation lands
within 16 nodes. `tests/eval_cb_test.cpp` replays the upstream loop against this
policy and asserts both properties:

```
g++ -std=c++17 -O1 -o eval_cb_test tests/eval_cb_test.cpp && ./eval_cb_test
```

Alongside that:
* `llama_context_params.abort_callback` interrupts `llama_decode`.
* The prompt is walked chunk by chunk with `mtmd_helper_eval_chunk_single`
  instead of one uninterruptible `mtmd_helper_eval_chunks`.
* `MainViewModel.cancelRun()` updates the UI immediately and bumps a run epoch,
  so a cancelled coroutine cannot overwrite a newer run's state.

### 8.4 Bounding the worst case

* The whole-page fallback is capped by **area** (`FALLBACK_MAX_PIXELS = 600_000`,
  about 3000 patches / 760 merged tokens), not by the long edge — a portrait page
  otherwise slips past an edge cap with twice the patches.
* Any single image is abandoned after 180 s via the same eval callback, with a
  message naming the vision token budget as the remedy.
* Layout is queried at `min(threshold, 0.3)` and the strict-threshold subset is
  preferred, so a page of faint detections gets cropped instead of triggering the
  expensive fallback.

### 8.5 What was *not* wrong

The layout preprocessing was verified against the real 130 MB ONNX model on a
host with ORT 1.32.0, using the app's exact tensors: correct regions on portrait,
landscape, blurred/noisy/tilted and plain-paragraph inputs; only a blank page
yields zero. `im_shape`, `image` and `scale_factor` are named inputs, so the
`nameFor()` fallback never engages. The one robustness fix was to skip non-float
outputs in `findBoxOutput` before asking for a float buffer — the model also
emits int32 class ids and `[N,200,200]` masks.

## 9. The v1.0.3 report: a 174-token crop still stalled

v1.0.3 confirmed the earlier fixes on device — `DOTPROD = 1`, `FP16_VA = 1`,
`flash attention is enabled`, layout returning 9 regions / 7 usable in 2.2 s —
and then stalled on the *first* region, a `paragraph_title` cropped to 812x168.
That is 696 patches / 174 merged tokens, roughly 0.63 TFLOP for the whole ViT.
119 s with no output is under 5 GFLOP/s, i.e. a few percent of what a Pixel 9
should do. So the remaining problem is not image size.

### 9.1 Why the log could not tell us where it stopped

`mtmd-helper.cpp` does **not** use mtmd's logger. It has its own
`mtmd_helper_logger g_logger` in `mtmd-helper-common.h`, whose `log_callback`
defaults to `fputs(text, stderr)`. `mtmd_log_set()` only assigns
`g_logger_state` inside `mtmd.cpp` and never touches the helper's logger.

On Android stderr is discarded, so every helper log was invisible — including
`encoding image slice...`, `image slice encoded in N ms`, and all of its decode
error messages. The last visible line was therefore `encode: copying image …`
from `mtmd-subcontext.cpp` (a different TU, correctly routed), and the absence of
anything after it was **not** evidence that the encoder was the thing hanging.
The image-embedding decode was equally silent.

Fix: call **`mtmd_helper_log_set()`**, which sets both loggers (`mtmd-helper.h:76`
— "Note: this also call mtmd_log_set() internally"). Also note
`mtmd_context_params.print_timings` is stored and never read at this commit, so
it produces no output at all; setting it is not a substitute.

### 9.2 Making the next report decisive

* Encode and decode are timed separately in our own JNI, mirroring upstream's
  `mtmd_helper_eval_chunk_single` exactly (`mtmd_encode_chunk` →
  `mtmd_get_output_embd` → `mtmd_helper_decode_image_chunk`). Upstream ignores
  `logits_last` for image chunks, so the split is semantically identical.
* The `cb_eval` checkpoint now logs the node range, op, tensor name and shape
  *before* computing each group, and the elapsed time after. A wedged group is
  named by the last line; a slow one is named by its delta. Interval lowered
  from 16 to 8 nodes for resolution.
* Per-region crop size, task and duration are logged by `OcrEngine`.
* The per-image deadline is 60 s rather than 180 s.
* Two A/B switches in Settings — **Flash attention** and **Interruptible
  encoder** — pass a bitfield to `nativeCreate`. v1.0.2 tested FA-off *without*
  dotprod and v1.0.3 tested FA-on *with* it; the other two combinations had never
  been run on device. Changing either releases the session.

### 9.3 A UI freeze found on the way

`releaseEngine()` called `engine.close()` inline, and `nativeFree` takes the
session mutex that a running encode holds. Opening Settings and toggling anything
during a stalled run would therefore block the main thread. Both `releaseEngine()`
and `clearPreparedModels()` now cancel and close on `Dispatchers.IO`, with the
model-file delete sequenced after the close so it cannot race the mmap.

## 10. v1.0.4 measured it: ~1 GFLOP/s, and it is not the graph

With the helper logger fixed and per-group timings in place, the device finally
produced numbers. A 696-patch crop (174 tokens):

| op of the group's last node | groups | mean ms |
|---|---|---|
| ADD | 7 | 6623 |
| MUL_MAT | 5 | 6540 |
| RESHAPE | 5 | 1887 |
| UNARY (gelu) | 1 | 6385 |
| ROPE | 1 | 3233 |
| FLASH_ATTN_EXT | 1 | 781 |
| CONT | 1 | 120 |

128 nodes in 99 s — **~773 ms per node**, including groups whose heaviest member
is a reshape. The group ending at `ffn_up` contains out-proj plus ffn_up, about
8.7 GFLOP, in 7.5 s: **~1.16 GFLOP/s**. Extrapolated over 927 nodes that is ~12
minutes per crop, which is exactly what was reported.

1 GFLOP/s is scalar-single-core territory. A Tensor G4 with four big cores and
fp16 arithmetic should be one to two orders of magnitude above this, so the
kernels being compiled in (confirmed: `DOTPROD = 1`, `FP16_VA = 1`) is necessary
but not sufficient — something is preventing them from running at speed.

Ruled out by this run:
* **Not the checkpointing.** With `checkpoints=off` (one uninterrupted graph
  compute) it was just as slow. The user tested both.
* **Not flash attention.** `FLASH_ATTN_EXT` groups are among the *cheapest*.
* **Not NNAPI.** That switch only affects the ONNX layout model, never the VLM.
* **Not image size.** 696 patches is tiny, and the cost per node is roughly
  flat regardless of the op.
* **Not layout.** It returns 9 regions / 7 usable in 2–3 s, every run.

### 10.1 The hypothesis this build tests

Android confines `THREAD_PRIORITY_BACKGROUND` threads to the `background`
cpuset, which is **little cores only**, and a thread inherits its scheduling
group from its creator. ggml's worker pool is created inside `nativeCreate`,
from a `Dispatchers.Default` coroutine worker whose priority we never set. If
those workers landed in `background`, four A520 cores at low priority would
explain both the throughput and the enormous per-node latency (a spinning
`ggml_barrier` waiting on a descheduled worker).

Two changes:
* `raiseWorkerPriority()` calls `Process.setThreadPriority(THREAD_PRIORITY_FOREGROUND)`
  before `nativeCreate` — and again immediately before it, because staging can
  suspend and resume on a different worker — and before each page.
* `snap_threads()` dumps, for every thread that has burned real CPU, its `comm`,
  nice, last CPU, `utime`, `stime` and **`/proc/self/task/<tid>/cpuset`**, before
  and after each encode. It then reports
  `parallelism = cpu_seconds / wall_seconds`.

That single number discriminates the remaining possibilities:
* **~1.0** — the workers are not running in parallel.
* **~4.0** — they are, and the kernels themselves are slow.
* **well under 1** — they are starved or blocked, not computing.

and `cpuset=/background` with `cpu=0..3` would confirm the little-core theory
directly. The CPU-threads slider (1–8) is already in Settings for cross-checking.

## 11. v1.0.5 answered it: the debug build was `-O0`

The foreground-priority hypothesis in §10.1 is **refuted**, and the replacement
is conclusive. Log `0e9a41efc97b` (Pixel 9, `61db8b8`):

```
thread[pre-encode]  tid=16558 DefaultDispatch nice=-2 cpu=7 cpuset=/top-app
thread[post-encode] tid=16570 DefaultDispatch nice=-2 cpu=5 utime=6192 cpuset=/top-app
thread[post-encode] tid=16571 DefaultDispatch nice=-2 cpu=4 utime=6162 cpuset=/top-app
thread[post-encode] tid=16572 DefaultDispatch nice=-2 cpu=6 utime=6038 cpuset=/top-app
prefill: vision encode ok in 62.16s, cpu=246.71s, parallelism=3.97x
```

So the threads were **already** in `/top-app`, on cores 4–7 (the A720/X4 cluster),
at `nice=-2`, and each accumulated ~61 s of user time over a 62 s wall clock.
Nothing was starved, parked on little cores, or blocked. All seven regions
behaved identically and returned 0 chars at the deadline.

Two more facts from the same log narrow it further:

* Cost tracks the **preprocessed** patch count, not the crop. A 268×48 title is
  upscaled by the PaddleOCR preprocessor to 812×168 (696 patches), so every
  region lands at 660–868 patches and costs ~60 s. Tiny crops are not cheap.
* Per-group timings are dominated by the matmuls inside each 8-node group, not
  by the op named at the group's end. `ffn_up`/`ffn_down` groups (6.9 GFLOP)
  take 7.4 s ⇒ **~0.93 GFLOP/s**, i.e. ~0.25 GFLOP/s per core — roughly 20×
  below even *scalar* peak for a 2.6 GHz A720, and ~100× below `sdot`.

That last number is the tell: no scheduling, memory or graph explanation fits
being slower than scalar code while burning four cores. The build does.

### The measurement

AGP maps a debuggable variant to `CMAKE_BUILD_TYPE=Debug` and leaves the Debug
flags **empty** — from the CI `CMakeCache.txt`:

```
CMAKE_BUILD_TYPE:STRING=Debug
CMAKE_CXX_FLAGS_DEBUG:STRING=
CMAKE_C_FLAGS_DEBUG:STRING=
```

No `-O` flag reaches the compiler at all, so clang's default `-O0` applies.
Nothing in `CMakeLists.txt` overrode it. Disassembling `.text` of the arm64-v8a
`libcycloptics.so` (`scripts/check_native_opt.py`):

| | before (`-O0`) | after (`-O2`) | release (`-O3`) |
|---|---|---|---|
| `.text` | 11,499,900 B | 5,586,276 B | 5,529,380 B |
| instructions | 2,874,975 | 1,396,569 | 1,382,345 |
| `fmla` | **132** | **1,613** | **1,643** |
| `sdot` | 534 | 891 | 891 |
| stack frames | **64,611** (22.47/1k) | **3,604** (2.58/1k) | **3,593** (2.60/1k) |
| vector arith / 1k insns | 1.10 | 7.27 | 7.63 |

`-O0` disables auto-vectorisation and forces every intermediate to the stack:
12× fewer FMLA, 18× more stack frames, half of all instructions being memory
traffic. The `sdot` instructions counted in §8 were present but surrounded by
spill code, which is why "SIMD is compiled in" was true and still misleading.

**Every device measurement in §8–§10 was taken on a debug APK, so all of it
measured `-O0` code.** That, not llama.cpp, is why the encoder looked two orders
of magnitude off; the LiteRT-LM comparison in §10 was against an unoptimised
baseline and must be re-run before it means anything.

### The fix

`app/src/main/cpp/CMakeLists.txt` appends `-O2` for `CONFIG:Debug` through
`add_compile_options()` before `add_subdirectory()`, so ggml, llama.cpp and
djvulibre all inherit it. Release keeps ggml's own `-O3`. `-g` and
`-fno-omit-frame-pointer` are kept so tombstones stay readable.

Appending matters. The first attempt rewrote `CMAKE_<LANG>_FLAGS_DEBUG` and was a
**silent no-op** (run 46491619630 emitted a byte-identical library) because those
variables are empty/undefined there. CMake places `COMPILE_OPTIONS` after
`CMAKE_<LANG>_FLAGS` and `CMAKE_<LANG>_FLAGS_<CONFIG>`, and the last `-O` wins, so
appending holds regardless of where the default comes from. The new CI guard is
what caught the no-op.

Confirmed from `compile_commands.json` after the fix:

```
ggml-cpu.c:    -g -O2 -fno-omit-frame-pointer -march=armv8.2-a+dotprod+fp16
ggml-quants.c: -g -O2 -fno-omit-frame-pointer
vlm_jni.cpp:   -g -O2 -fno-omit-frame-pointer
```

`scripts/check_native_opt.py` asserts the shipped library is optimised, using
stack-frame and vector-arithmetic density rather than symbol names (which R8 and
strip remove). It fails on the old debug `.so` and passes on the new debug and
release ones; CI runs it on every APK. `scripts/report_native_flags.py` prints the
real command line alongside it, so intent and reality can be compared directly.

### Still open

* Re-measure encode time and end-to-end page time on the device with `-O2`.
  Until a log shows a region completing **with text**, the stall is not fixed.
* Three `SEGV_MTESERR` tombstones (17:54, 17:55, 18:18) precede the measured run
  in this log — real MTE tag faults, i.e. a genuine memory bug, unrelated to
  optimisation and still to be diagnosed.
* The preprocessor's minimum-area upscale means a 268×48 title costs as much as
  a full table. Worth revisiting once the kernels run at the right speed.

## 12. LiteRT-LM as a second recognizer (v1.0.7)

Kept **alongside** llama.cpp, not instead of it: §11 removed the performance
argument for a rewrite, and the GGUF path stays the default until a device log
says otherwise. A `.litertlm` bundle in the Models screen selects LiteRT-LM;
clearing that slot falls back to the GGUF pair.

### Detection is from the bytes, not the name

`LiteRtLmHeader` reads the container header — 1080 bytes on both published
bundles — and finds the `tf_lite_prefill_decode` section. Measured:

| section | fp16 bundle | int8 bundle |
|---|---|---|
| `tf_lite_prefill_decode` | 725,540,096 B | 375,345,152 B |
| the other seven | identical | identical |

So a threshold at 550 MB separates them, and a renamed download still resolves.
There is no quantisation key in `system_metadata` — only authors, a uuid and a
timestamp — which is why the section table is the signal.

Two entry points: `read(File)` for a staged path and `read(InputStream, fileBytes)`
for the SAF picker, so identifying a 1.4 GB pick costs about a kilobyte of I/O and
no staging. Both are verified against real headers on the JVM, along with the
policy they feed (`tests/litertlm_header_check.kt`, 15 assertions).

### Variant decides the backend

`LiteRtLmPolicy`: int8 ⇒ CPU, fp16 ⇒ GPU, unknown ⇒ CPU. The int8 bundle
quantises the decoder's 127 linears per output channel; those are CPU kernels, and
the GPU delegate wants fp16 weights. Settings can force either, and the reason is
always logged and shown rather than silently degraded.

Vision follows the decoder so both halves share one delegate and one weight cache.
`visionBackend = null` would disable image input entirely.

### Three failure modes designed around

1. **Closing a conversation during native work segfaults** in `liblitertlm_jni.so`.
   Cancel uses `cancelProcess()`, then waits for `onDone`/`onError`, and only then
   closes. If no terminal callback arrives within 15 s the conversation is
   deliberately leaked rather than closed — a leak is recoverable, a SIGSEGV is not.
2. **GPU init fails outright on some SoCs.** A GPU choice that cannot initialise
   retries on CPU and labels the session "CPU (GPU fallback)".
3. **Android 12+ hides vendor OpenCL unless declared.** The manifest now lists
   `libOpenCL.so`, `libOpenCL-pixel.so` (Google Tensor — the Pixel 9 test device),
   `libOpenCL-car.so` (Qualcomm) and `libvndksupport.so`, all `required="false"`.
   Without these the delegate falls back silently and the UI would claim GPU while
   running on CPU.

A fresh conversation per crop, greedy sampling (`topK=1`, temperature 0), and the
task prompt as text next to the image: PaddleOCR-VL is task-prompted and carrying
history between regions degrades it.

### API surface, read from the AAR

Signatures were taken from `litertlm-android-0.19.1` with `javap`, not from memory:
`Backend.CPU(threadCount: Int?)` (`numOfThreads` is deprecated),
`EngineConfig(modelPath, backend, visionBackend, audioBackend, maxNumTokens,
maxNumImages, cacheDir, ...)`, `Contents.of(vararg Content)`,
`Content.ImageBytes(ByteArray)`, and
`sendMessageAsync(Contents, MessageCallback, ...)`. `LiteRtLmEngine` type-checks
against the AAR's own `classes.jar` on a workstation (tests/README.md).

Version choice: **0.19.1**. The model card claims validation on 0.19.0–0.19.2, but
0.19.2 was never published to Google Maven; 0.20.0 exists but is outside the
validated range. Every version ≥ 0.18.1 requires `kotlin-reflect:2.4.0`, so the
Kotlin bump to 2.4.0 was unavoidable — it landed separately in `676b0e0`.

### Not yet measured

No device run of this path exists. The published benchmarks in §10 were taken by
the model authors on other hardware, and our own llama.cpp baseline in that
section was `-O0` and must be re-taken. Until a log shows a region completing with
text on this engine, treat it as unverified.

## 13. `-O2` did not fix it — §11 was a real bug, not the cause

The v1.0.6 build (`3909833`, versionCode 7) was verified optimised at both the
command line and the binary level, and the device still spent about a minute per
region and returned nothing. So the `-O0` finding, while genuinely a bug worth
fixing, **does not explain the slowdown**. The claim in §11 that it does is
withdrawn.

Two things went wrong with that diagnosis and are worth recording:

* The optimisation was real but its effect was assumed, not measured. A 12× rise
  in `fmla` count proves the code changed, not that the encoder got faster.
* The CI flag report printed `ggml-quants.c` and `ggml.c`, which belong to the
  base `ggml` target and legitimately carry no `-march`, alongside `ggml-cpu.c`
  which does. That looked like the ARM flag was missing from the kernels. It is
  not: ggml attaches `ARCH_FLAGS` to the whole `ggml-cpu` target
  (`target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS})`), which
  includes `arch/arm/quants.c`. The report now prints the ARM kernel files
  explicitly so this cannot mislead again.

### What the numbers actually require

For the encoder shape (1152×1152 projection, 696 patches, 27 layers) the whole
vision tower is roughly 573 GFLOP. At the measured ~1 GFLOP/s that is ~9.5
minutes, which matches the original ">10 min whole page" report; 62 s only gets
through about 3.5 of 27 layers.

~1 GFLOP/s across four Cortex-A720/X4 cores is ~0.1 FLOP/cycle/core. Scalar fp32
would be ~5 GFLOP/s per core; fp16 NEON nearer 80. Being 300× below the vector
path *and* 20× below scalar is not an optimisation-level problem. It is the
signature of an inner loop doing something per element that it should not —
a table lookup, a conversion, or a memory stall.

### The experiment that separates the possibilities

`nativeSelfTest` multiplies that exact shape with no model, no image and no
tokenizer, and reports GFLOP/s for:

| case | what it distinguishes |
|---|---|
| fp16, 1 thread | baseline single-core throughput |
| fp16, N threads | whether parallelism helps at all |
| fp16, `use_ref` | whether the "optimised" path is already the reference path |
| fp32, 1 thread | whether fp16 specifically is the problem |
| fp32, N threads | fp32 scaling |

It also logs per-core `scaling_cur_freq` before and after, and
`PR_GET_TAGGED_ADDR_CTRL`. MTE is enabled for debuggable apps on capable devices
— the three `SEGV_MTESERR` tombstones in log `0e9a41efc97b` prove it is active
here — and synchronous tag checking is a debugging aid that can dominate a
memory-bound kernel. That has not been ruled out by measurement.

Reachable from Settings › Run throughput self-test, ~20 s, results in the log.
Until it runs, the cause is unknown and no further speed claim should be made.

### Also fixed this round

The device capture for `3909833` contained **zero** app lines: 161 `liblog:
dropped=` notices, 521 records lost. Optimised code logs faster than logd accepts,
so logcat cannot be the diagnostic channel. `DiagLog` writes a file the app owns,
the JNI layer appends to the same path, and Settings can export it.

And an empty result is no longer silent: a region that threw was logged and turned
into `""`, so a page where every region failed produced an empty document with no
error. The run now reports how many regions failed and the first reason.

## 14. Self-test: ggml is fast, and LiteRT-LM already reads text

### The self-test settles the ggml question

Pixel 9, `fa939be`, 1152×696×1152 = 1.85 GFLOP per multiply:

| case | time | GFLOP/s |
|---|---|---|
| fp16, 1 thread | 105.8 ms | **17.45** |
| fp16, 4 threads | 58.5 ms | **31.58** |
| fp16, `use_ref`, 1 thread | 107.1 ms | 17.25 |
| fp32, 1 thread | 30.5 ms | **60.57** |
| fp32, 4 threads | 28.3 ms | **65.22** |

`tagged_addr_ctrl = 0x7fff7` — MTE **is** enabled (sync+async, mask 0xfffe), and
ggml still hits 17–65 GFLOP/s with it on. So MTE is not crippling the kernels
either. Cores 4–6 read 1795 MHz before the run and 648 MHz after (idle), core 7
2687 → 3105 MHz; no evidence of a frequency cap.

**ggml matmul is 17–31 GFLOP/s for fp16, not 1 GFLOP/s.** The whole 573 GFLOP
vision tower should take ~18 s at that rate, not ~8 minutes. The encoder's
per-group timings therefore do not reflect matmul throughput, and the remaining
gap is in the encoder graph rather than in the kernels, the compiler, MTE or the
scheduler. Two oddities worth following when that is picked up again: `use_ref`
costs the same as the normal path, and fp16 is 3.5× *slower* than fp32, which
suggests the fp16 path converts to fp32 rather than using fp16 arithmetic.

The llama.cpp encoder question stays open. It is no longer on the critical path,
because of the next result.

### LiteRT-LM works — we were discarding its output

Log `a58614611415`, both bundles, same page:

| | region 1 (268×48 title) | region 2 (994×48 title) |
|---|---|---|
| int8 → CPU | 10.6 s, **12 chars** | 60 s deadline, **396 chars** |
| fp16 → GPU | 19.5 s, **12 chars** | 60 s deadline, **454 chars** |

Backend selection worked exactly as designed (`int8 decoder → CPU`, fp16 on GPU),
the XNNPACK weight cache was written beside the staged model, and text came back.
The run still ended empty for two reasons, both ours:

1. **A stopped task was treated as a total failure.** LiteRT-LM reports
   `CANCELLED: Task cancelled` through `onError`, so `failure` was set and the 396
   characters already streamed were thrown away. Partial output is now returned.
2. **Markdown was only published per page.** Cancelling during region 2 discarded
   region 1 as well. Text is now published after every region.

### Why region 2 rambles

A `paragraph_title` should be a dozen characters, not 400. These bundles use a
**static 560×560** vision input, so a 994×48 crop is stretched from 20:1 to 1:1 —
glyphs become tall and narrow and the model invents text until it runs out of
budget. The 5.6:1 crop, distorted far less, returned a sensible 12 characters.
Crops are now letterboxed to square on white before encoding, so the aspect ratio
survives.

Also capped `maxNumTokens` at **4096**: the bundles carry a 4096-entry KV cache and
we were passing the llama.cpp default of 8192, allocating a cache the model cannot
use.

### Still open

* Per-region latency is well above the model card's numbers (10.6 s for a tiny
  crop vs 3.91 s for a whole page). Creating a fresh conversation per region is
  the first thing to examine.
* A `SEGV_MTESERR` crash at 20:08:35 with `OcrEngine.close` on the stack — a real
  memory bug in teardown, separate from any of the above.

## 15. The vision graph's real shape, read out of the bundle

Everything above about the LiteRT-LM vision input was inference. It is now
measured. The `.litertlm` section table gives byte offsets, and the section
payload is a plain TFLite flatbuffer (`TFL3` at offset 4), so the input and output
tensors can be read directly. Fetched by HTTP range — only the 14 MB encoder
section, not the 1 GB bundle:

```
tf_lite_vision_encoder  INPUT   [1, 560, 560, 3]   serving_default_args_0
tf_lite_vision_encoder  OUTPUT  [1, 1600, 1152]    serving_default_output_0_output
```

Two consequences, and the second is the important one.

**The 560x560 input is static**, which confirms the letterbox change in §14: a
994x48 crop really is stretched from 20:1 to 1:1 unless we pad it first.

**The output is a fixed 1600 tokens.** Not "up to", not proportional to the crop —
1600, always. A 268x48 title and a full page pay exactly the same prefill. So:

* Per-region cost has a large fixed floor that no amount of crop shrinking
  removes. Making crops smaller does not make a region proportionally cheaper.
* The lever that remains is **decode**, and that is where the device log shows
  the waste: a `paragraph_title` emitted 396 chars (int8) and 454 (fp16) and was
  still generating at the 60 s deadline. A title is one line.

`RegionBudget` now caps output per label — 96 tokens for titles, 64 for
furniture/seals, 256/512 for formulas, 768 for charts, and the full budget for
body text and tables, which genuinely need it. Caps are generous relative to what
the region should hold, so they bound runaway generation rather than truncate
real output. Seven assertions cover this in `tests/litertlm_header_check.kt`.

This also explains why the earlier "shrink the crops" instinct was only half
right: it fixes legibility (and therefore accuracy), but it cannot fix latency,
because prefill is fixed at 1600 tokens regardless.

### Method note

The local `full-*.litertlm` fixtures are **sparse** — 256 KB of real header
followed by a hole (`du` 256K vs `--apparent-size` 993M). Reading a section out of
them returns all zeros, which first looked like a flatbuffer parsing bug. The
offsets were fine; the bytes were never there. Verify against a range fetch of
the real file before believing a parse failure.

## 16. Confirmed working on device — and the table defect it exposed

Run `0d9dc4b12ab4`, **v1.1.1 / code 12 (`1214f69`)**, fp16 bundle on GPU, same page
as every previous capture. **All 7 regions completed with text. No cancellation,
no deadline, no tombstone.** This is the first capture that meets the acceptance
criterion.

| # | label | crop | budget | ms | chars |
|---|---|---|---|---|---|
| 1 | paragraph_title | 268x48 | 96 | 8634 | 12 |
| 2 | paragraph_title | 994x48 | 96 | **6395** | **54** |
| 3 | text | 263x49 | 1536 | 6228 | 65 |
| 4 | table | 616x117 | 1536 | 9109 | 305 |
| 5 | figure_title | 712x49 | 1536 | 6704 | 114 |
| 6 | table | 866x197 | 1536 | 10400 | 467 |
| 7 | text | 870x119 | 1536 | 12926 | 706 |

Regions total **60.4 s**; layout 2.2 s; engine init 8.2 s.

Against `667b112` on the identical page: region 1 took 27.5 s and region 2 burned
the full 60 s producing 434 runaway characters that were then discarded — 87.7 s
for **zero** output. Now the whole page yields 1723 characters in 60.4 s.

Region 2 is the cleanest evidence that both §14 fixes did their job: **60162 ms ->
6395 ms (9.4x)** and **434 runaway chars -> 54 correct ones**. The text is
"A 2.78-trillion-parameter model. One CPU. 8 GB of RAM." — the actual subtitle.
Letterboxing removed the 20:1 distortion that made the model invent text, and the
96-token cap stopped it rambling. Note the cap alone would only have truncated the
rambling; the letterbox is what made the output *correct*.

### What the earlier capture also showed

In `fbb6f071404a` (code 10), region 1's 27.5 s was almost entirely **lazy graph
construction**, not inference: `compiled_model` for the 1774-node vision encoder,
then the vision adapter, then two rounds of `kv_cache_*` buffer setup, all inside
the first `sendMessageAsync`. `Engine.initialize()` returning does not mean the
vision path is warm. Region 2 showed none of that, so the graphs are cached in the
Engine and a fresh Conversation per region is *not* the per-region tax I suspected
in §14. That hypothesis is withdrawn.

### The remaining defect: tables were emitted as raw OTSL

The output contained `<fcel>`, `<ecel>`, `<lcel>`, `<nl>` verbatim. `HtmlTable`
only parses `<table>`, so PaddleOCR-VL's **OTSL** stream fell straight through.

OTSL (Lysak et al., arXiv:2305.03393, as used by Docling/SmolDocling) is a flat
token grid: `fcel` content cell, `ecel` empty, `lcel` left-looking (colspan),
`ucel` up-looking (rowspan), `xcel` 2-D span, `nl` end of row, plus `ched`/`rhed`/
`srow` header variants. `markdown/OtslTable.kt` now parses it, flattening spans the
same way `HtmlTable` does, and handles open / self-closing / closed serialisation
and an optional `<otsl>` wrapper. Cells contain a literal `\n` for line breaks and
sometimes a literal `|`; both are handled (the pipe escaped, not treated as a
column).

`tests/otsl_table_check.kt` uses the **verbatim device output** as its fixture, not
a synthetic table: 27 assertions, all passing, wired into CI. The 4x5 "machine /
RAM / time per token" table now renders correctly. The badge table stays ragged
because the model itself mis-segmented it (9 cells in row 1, 10 in row 2) — a model
accuracy limit, not a conversion bug; the converter preserves every character and
pads to a uniform width.

## 17. The layout tab, and why the threshold needed a window

The logs from `cycloptics-log-2.txt` show what the automatic threshold was doing
unseen:

```
1457x2048 -> 7 regions, 3 usable
  [doc_title:0.37, header:0.42, text:0.30, text:0.52, text:0.62, text:0.32, text:0.80]
2424x1080 -> 8 regions, 7 usable
  [text:0.41, text:0.40, content:0.54, text:0.38, text:0.39, text:0.35, text:0.38, text:0.47]
```

The first page lost its **document title at 0.37** and two body blocks, and nothing
in the UI said so. The second cleared the threshold nowhere, so the relaxed rule
kicked in and kept seven blocks of a phone screenshot. Both outcomes were invisible
and neither was correctable.

### What changed

Detection now runs down to `DETECTION_FLOOR = 0.05`, far below the display
threshold, and **every** rectangle is published to the UI with its probability.
The default selection is byte-for-byte the old behaviour, so an untouched run
reads exactly what it read before; the difference is that the rest is now visible
and one tap away. `tests/layout_selection_check.kt` asserts the defaults reproduce
both runs above (3 and 7), so the new window cannot quietly change the pipeline.

`recognizePage` was split in two:

* `analyzeLayout(page, index)` — detection plus default selection plus a preview.
  Runs before any reading, so the queue is visible from the start.
* `recognizeRegions(...)` — walks the queue, asking `RegionSelection.isEnabled(id)`
  **at the moment it reaches a region**, not from a snapshot. Switching something
  off therefore skips work that has not happened yet.

The ViewModel, not the engine, now owns the assembled Markdown: it keeps
`regionBlocks: id -> block` and rebuilds from the live selection. That is what makes
a toggle remove text already read, and put it back **without reading the image
again**. Two passes bound the catch-up for regions enabled after the first pass
went by — bounded, so toggling cannot spin forever.

A hand-edited Markdown is replaced by a toggle, because the Layout tab is the
source of truth for what the document contains. The user is told rather than left
to discover it.

Previews are stored as JPEG bytes capped at 900 px, not bitmaps: a 30-page document
would otherwise keep 30 page bitmaps alive for the whole run. The UI decodes only
the page it shows, keyed on the array so it decodes once.

### The rest of this change

* **Share target.** `ACTION_SEND`, `ACTION_SEND_MULTIPLE`, `ACTION_VIEW` for images,
  PDF and DjVu. DjVu is listed under five MIME types because senders disagree, and
  the handler sniffs the header anyway (`%PDF`, `AT&T`) rather than trusting the
  label. `application/octet-stream` is accepted for *open with* but deliberately
  not for *share*, so the share sheet does not offer to open every unknown binary.
  `singleTop` + `onNewIntent` so a second share does not stack a new task, and the
  intent is only acted on when `savedInstanceState == null` so a rotation cannot
  restart a run.
* **Exit confirmation** on leaving the result page, from both the toolbar arrow and
  the back gesture. The message adapts: running, unsaved edits, or recognised text.
* **The pencil/eye button is gone.** It duplicated the tabs and could disagree with
  them.
* **Tab positions persist.** The three scroll states and the editor's
  `TextFieldValue` are hoisted above the tab branches. A scroll state created
  inside a branch dies when that branch leaves composition, which is exactly why
  every tab switch used to jump to the top.
* **Models screen** is now Layout model → divider → Recognizer model → LiteRT-LM →
  *or* → llama.cpp (decoder + vision tower), with an "In use" badge on the active
  engine. The fp16/GPU bundle is listed first and the int8 note no longer claims to
  be "faster on CPU" — it is a smaller download, and on this device the GPU bundle
  is the one that completes pages.
* **Home** names the engine that will actually run. It previously printed GGUF
  details even when a LiteRT-LM bundle was selected.
* **The CPU/GPU setting is removed.** The bundle's header decides; a stored
  preference from an older build is cleared so nothing invisible can force a
  backend. The GPU→CPU retry on delegate failure stays.

### Still open

llama.cpp still times out at 60 s per region on the same page where LiteRT-LM
finishes all seven in ~60 s total. §16 stands: the encoder's ~1 GFLOP/s is not
matrix throughput (the self-test measures 17–31), and that gap is unexplained.

## 18. Direct manipulation of the layout, and a queue that outlives the run

The first layout tab (§17) made the dropped regions visible, but everything still
went through a checkbox list and a page selector. This round makes the preview
itself the control, and fixes three things that were structurally wrong.

### The queue had to stop being a loop

`recognizeRegions` walked a page's candidates twice and returned. That shape
cannot serve the requirement "ticking an unprocessed rectangle must queue it, even
if all other processing is finished" — once the function returned, there was
nothing left to accept work.

So the engine now exposes `recognizeOne(page, pageIndex, candidate, images,
figureIndex)` and the ViewModel owns a **pump**: one coroutine per document
session that asks `WorkQueue.nextRegion(...)` after every region and, when there is
nothing to do, suspends on a conflated channel instead of exiting. Ticking a
rectangle sends a signal; the pump wakes and scans again.

`nextRegion` is a *scan*, not a snapshot list, and that is the whole design. It is
re-evaluated between regions, so:

* a tick mid-run joins the queue without interrupting the region in flight;
* a tick after the run finished is still served;
* a reorder takes effect on the very next region;
* a removed page stops contributing work immediately.

Layout analysis for **all** pages runs before any reading. Layout is ~2 s a page
against ~9 s a region, so front-loading it means every page is visible,
reorderable and removable before expensive reading is spent on it — which is what
makes the cross button worth having.

Because a late tick may need a page whose bitmap was recycled, the `PageSource`
stays open for the session and pages are re-rendered on demand through a two-entry
cache. Re-rendering is cheap next to reading; holding every page of a long
document as a Bitmap is not affordable.

Cancel now clears the queue and stops native work but **keeps the session**, so a
rectangle ticked afterwards is still read. The engine resets its cancel flag at
the start of each `recognize`. Two different `CancellationException`s arrive at
that catch site — the engine's abort and a real coroutine cancellation — and they
are told apart by `currentCoroutineContext().isActive`, not by exception class
(`JobCancellationException` is internal to kotlinx.coroutines).

### Ids must not follow position

Region ids were already `pageIndex * 10_000 + detectionIndex`, assigned once at
detection. Reordering permutes `LayoutPage.candidates` and touches nothing else, so
`regionBlocks[id]` keeps pointing at the right text. Re-deriving ids from list
position would silently swap two regions' text — the tests assert this explicitly.

Page markers are now numbered by **position in the assembled document**, with
`(source N)` appended when it differs, so a reordered document reads correctly and
is still traceable to the file it came from.

### Tapping the preview

`LayoutHitTest` is pure Kotlin so the coordinate maths is host-tested. Two rules
were not obvious:

* **The caption is not a click target.** It is drawn lowered into the top of the
  box, with a text shadow rather than a plate so it stays legible on white paper
  and on a dark photograph. The strip it occupies is excluded from hit testing,
  capped at half the box height so a short box does not become wholly dead.
* **Smallest box wins.** With overlapping detections, a small rectangle inside a
  large one has to stay reachable.

Zoom is `transformable` + `graphicsLayer`, with the tap detector on the **outer,
untransformed** Box. That placement matters: inside the graphicsLayer the tap
coordinates would already be transformed, and every hit would be wrong when
zoomed. `imagePoint` inverts the centre-pivoted zoom and then the
`ContentScale.Fit` letterbox. Strokes and captions are divided by the zoom scale so
they keep a constant size on screen instead of swelling over the rectangles.

The tap callback is read through `rememberUpdatedState`, not by keying
`pointerInput` on the scale — rekeying would cancel an in-flight tap on every zoom
step.

### Reordering by press and drag

`detectDragGesturesAfterLongPress` on a drag handle. The long press is the point: a
plain drag detector would swallow the vertical swipes the list needs to scroll.
The handle is keyed on a **stable id**, never the index, because reordering changes
the index and rekeying on it would cancel the drag after the first step.

### Manual edits are an override, not a casualty

Hand-edited Markdown is stored as `manualMarkdown` and wins over the assembly. A
toggle, reorder or page removal that would regenerate it raises a dialog naming
the action; confirming clears the override and applies, declining never applies it
— which is what undoes the gesture. The toast is gone, replaced by a persistent
banner in the Markdown tab with a "Use generated" escape hatch.

### Two bugs found in review, not by the compiler

* `finishIfIdle` read a `UiState` snapshot captured *before* `rebuildMarkdown()`, so
  the empty-result explanation was computed from the previous document.
* A failed region stayed in `readRegions`, so toggling it off and on could never
  retry it. Clearing a failure now clears the read mark too.

### Verification

58 host assertions (up from 26) cover selection defaults, assembly, reordering with
id stability, caption-aware hit testing, zoom/pan inversion, and the queue
semantics including the tick-after-finish case. OTSL stays at 27. Compose and
coroutines cannot be compiled here — no Android SDK — so the UI is verified by CI
and needs a device for gesture feel.

## 19. Retyping regions, page tabs, and rows that show what they read

### The type is not a label

`LayoutAnalyzer.LABELS` has 25 PP-DocLayoutV3 classes, and the label drives three
separate things: `taskFor` picks the recognition prompt, `RegionBudget.maxTokens`
picks the budget, and `render` picks the post-processing. A table the detector
called `text` comes back as a paragraph of raw OTSL tokens; retyped to `table` it
comes back as a Markdown table. So the type dialog offers **all 25 classes plus the
whole-page fallback**, most useful first, each with a line saying what it does.
The host test asserts every detector class is offered — a missing one would be a
region the user cannot correct.

Retyping therefore has to invalidate the old block: it was produced by a different
task and rendered by a different rule. `LayoutEdit.SetType` drops the block, clears
the read and failed marks, and re-queues the region if it is enabled. It goes
through the same override confirmation as any other layout edit.

### Page tabs, dragged by their labels

Page selection is back to tabs, and the tab **label** is the drag handle: hold and
drag sideways to reorder. Selection is stored as the source page index, not a
position, so it follows its page through a reorder and falls back to the first page
when the selected one is removed. Pending pages get a tab from the start, so the
document's extent is known before analysis reaches them.

### Rows: four independent targets

The row now carries a cross (remove), a checkbox (include), a drag handle
(reorder), and a text area (tap to focus, long-press to retype). The click and
long-press handlers sit on the **text column only**, not the whole card: with them
on the card, a long press on the drag handle could also open the type dialog,
because whether the drag detector's long press consumes the down event is an
implementation detail worth not depending on.

Drag now moves the row itself. `DragState` holds the active key and the residual
delta; the row applies it as `translationY` with a raised `zIndex`, and committing
a step moves its slot while the residual keeps it under the finger.

### Tap a row to see its region

`LayoutHitTest.frameBox` returns the scale and translation that frame one box, and
it is the exact inverse of `imagePoint` — the host test frames a box and then taps
the view centre to confirm it lands on the box centre. Pan is clamped to the
content, so a box in the corner is approached as far as the image allows rather
than dragged off screen.

Scrolling uses the difference of two root positions plus the current scroll:
`imageY - containerY + scrollState.value` is the preview's stable content offset,
which is what `animateScrollTo` needs.

### Two small fixes

The caption shadow on an **unselected** region was the same 4 px as a selected one,
which smudged the de-emphasised labels; it is now 1.2 px. And each read row shows
the beginning of its text, with Markdown scaffolding stripped — a row reading
`$$` or `![Figure](…)` tells the user nothing, so formulas lose their delimiters,
headings lose their hashes, and an image region simply says "figure".

### Verification

83 host assertions, up from 58. Compose still cannot be compiled here; CI compiles
it and the gesture feel needs a device.

## 20. Gesture continuity, scroll framing, and single-dollar LaTeX

### 20.1 A drag that dies after one swap

The symptom was precise: a row (or page tab) dragged correctly until it moved one
slot, then the gesture became a screen scroll. The cause was **positional
composition**, not the gesture detector.

`forEachIndexed { i, c -> CandidateRow(...) }` gives each composable an identity
derived from its *slot*. Committing a reorder puts a different candidate in that
slot, so `pointerInput(candidate.id, …)` sees its key change. Per
[Understand gestures](https://developer.android.com/develop/ui/compose/pointer-input/understand-gestures),
changing a `pointerInput` key **cancels and restarts** the handler — the in-flight
`detectDragGesturesAfterLongPress` coroutine is cancelled, nothing consumes the
remaining moves, and the ancestor `verticalScroll` claims them.

The fix is `key(c.id) { CandidateRow(...) }` (and `key(p.pageIndex)` for tabs). The
composition, its `remember`ed state and its running `pointerInput` coroutine now
travel with the item, so the detector is never restarted mid-gesture and the drag
lasts until the finger lifts. Two supporting changes:

* the travel accumulator moved from a per-composable `remember` into `DragState`,
  so even a hypothetical recomposition cannot zero it mid-drag;
* `onStep` / `currentStep` still close over the *current* index via
  `rememberUpdatedState`, which is correct precisely because `key` keeps that
  lambda bound to the same candidate as its slot changes.

`detectDragGesturesAfterLongPress` remains the right detector: it waits for a long
press before consuming position changes, so ordinary scrolling is untouched.

### 20.2 Why the row tap scrolled the wrong way

`Modifier.verticalScroll(...)` is a layout modifier that offsets its content. A
modifier placed **after** it in the chain is inside the scrolled content and moves
with it. The old code was

```kotlin
Column(Modifier.fillMaxSize().verticalScroll(scrollState).onGloballyPositioned { containerY = … })
…
scrollState.animateScrollTo((imageY - containerY + scrollState.value).roundToInt())
```

`containerY` was therefore already a *content* coordinate, `imageY - containerY`
was already the content offset, and adding `scrollState.value` counted the scroll
a second time — overshooting downwards into the list, exactly as reported.

Both measurements are now taken inside the content (an inner `Column` carries
`contentY`, the preview `Box` carries `imageY`). Their difference is
scroll-independent and is precisely what `animateScrollTo` expects, so the top of
the image preview lands at the top of the viewport, already zoomed by `frameBox`.

### 20.3 Captions inside the rectangle are click targets

`LayoutHitTest.hit` used to subtract a caption band from every box. That was right
when captions were drawn outside; they are now drawn inside, so the band is part
of the region the user sees and taps. The parameter is gone. A caption that spills
outside a very short box lies outside the box bounds and is consequently not a
hit, so the "outside is not a target" rule still holds without special-casing.
Smallest-area-wins is unchanged, so nested boxes stay reachable.

### 20.4 Single-dollar inline LaTeX

Verified against the 4.6.2 sources rather than assumed. `JLatexMathInlineProcessor`
matches

```java
Pattern.compile("(\\${2})([\\s\\S]+?)\\1")
```

so Markwon's **inline** delimiter is `$$…$$`, not `$…$`, and inline nodes are off
unless `MarkwonInlineParserPlugin` is registered (`io.noties.markwon:inline-parser`,
package `io.noties.markwon.inlineparser`) and `inlinesEnabled(true)` is set.
PaddleOCR-VL emits `$…$` for `inline_formula`, so `markdown/InlineMath.kt` rewrites
single to double dollars before rendering.

The rewrite is conservative because a document may legitimately say "costs $5 and
$10". A span converts only if it carries a LaTeX command, `^`, `_`, `{` or `}`, or
else is short, contains a letter, and is either space-free or contains an operator.
Pure numbers never convert. Fenced code, inline code, existing `$$…$$` and `\$` are
shielded behind placeholders first, so none of them is touched, and a span may not
cross a newline. The rewrite is applied only when the LaTeX plugin actually
initialised, so a plugin failure cannot leave literal `$$` on screen.

### 20.5 About screen facts

Every version on the About screen now comes from a `buildConfigField` generated
from the version catalog, so the screen cannot drift from what was linked in. This
also fixed real drift in `docs/FDROID.md`, which still claimed Kotlin 2.2.21 and
Compose BOM 2026.11.01 while Gradle pinned 2.4.0 and 2026.06.01.

Licences were checked at their sources. JLaTeXMath-Android is GPL-2.0-or-later
**with an explicit linking exception**, so it does not by itself impose the GPL —
DjVuLibre does, which is why the app is GPL-3.0-or-later. LiteRT-LM 0.19.1 is
Apache-2.0 and pulls Gson 2.14.0 (Apache-2.0), now listed. ONNX Runtime's repository
has no `LICENSE` file at the expected paths, so its entry links to the MIT text
declared in its own POM. Each licence is a `LocalUriHandler` link; opening one hands
off to the browser and needs no permission of ours.

## 21. Shipping state at 1.0.0

The version string was reset to **1.0.0** and the earlier `v1.0.0`–`v1.0.4` tags
and GitHub releases were deleted, so 1.0.0 is the first published release. The
`versionCode` was **not** reset: it continues at **18**. Android and F-Droid
compare `versionCode`, not `versionName`, so resetting it would have made the new
APK a downgrade that refuses to install over an existing build. The two numbers
are independent and this is the intended combination.

### What actually works

| Path | State |
| --- | --- |
| PP-DocLayoutV3 on ONNX Runtime | works; ~2.2 s per page on a Pixel 9 |
| PaddleOCR-VL via LiteRT-LM, fp16 → GPU | **works, recommended**; GPU init ~8.2 s, 7/7 regions in ~60 s |
| PaddleOCR-VL via LiteRT-LM, int8 → CPU | works; smaller download, less RAM |
| PaddleOCR-VL via llama.cpp / GGUF | **open defect** — encoder stalls, regions hit the 60 s deadline with 0 chars |

The ggml self-test measures ~31.58 GFLOP/s on the same device, so the GGUF stall
is not the GEMM kernels. The loss is somewhere else in the mtmd encoder pipeline
and has not been found. The path is kept selectable and documented rather than
removed, and the README and `docs/MODELS.md` both say plainly that it is not the
recommended route today.

### Documentation reconciled with the code

`README.md` and `docs/MODELS.md` had drifted into describing a GGUF-only app: a
two-stage diagram with no LiteRT-LM branch, "three model files", and a 1.31 GB
balanced profile presented as the default. Both now lead with the LiteRT-LM
bundle, give the real per-profile totals (fp16 ≈1.52 GB, int8 ≈1.17 GB, GGUF
≈1.31 GB including the 130 MB layout model), and describe the layout editor that
actually shipped.

Two facts were corrected against the source rather than repeated from prose:

* the int8/fp16 switch reads the **decoder section size inside the `.litertlm`
  header** (`LiteRtLmHeader`, threshold 550 MB, midway between the measured ~375 MB
  int8 and ~726 MB fp16 sections) — not the size of the file on disk;
* the signing certificate is **SHA384withRSA**, not the "SHA382withRSA" that
  `docs/SIGNING.md` claimed, and its subject carries `L=Unknown, ST=Unknown`.
  Verified with `keytool -list -v` against the actual keystore.

`metadata/en-US/full_description.txt` was updated for the same reasons, and the
changelogs for the withdrawn preview builds were removed, leaving only the one
for the shipping `versionCode`.
