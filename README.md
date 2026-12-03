# Cycloptics

Offline document OCR for Android. Photograph a page, open a PDF or a DjVu file,
and get clean Markdown — headings, tables, LaTeX formulas and figures — without a
single byte leaving the phone.

<p align="center"><img src="metadata/en-US/images/icon.png" width="128" alt="Cycloptics icon: one eye on a page"></p>

**Current release: 1.0.0** (`versionCode` 18 — the code keeps counting up so
existing installs upgrade normally; the version string starts fresh at 1.0.0).

## What runs inside

The full **PaddleOCR-VL** pipeline, both stages, on device:

```
page bitmap
   │
   ├─ PP-DocLayoutV4 / V3 ── ONNX ──► ONNX Runtime (CPU, NNAPI optional)
   │     25 region classes, one forward pass. V4 predicts quads and
   │     decodes reading order from its relation matrices; V3 emits it.
   │
   ├─ crop + task prompt per region
   │
   └─ PaddleOCR-VL-1.8 / 1.6-0.9B
         ├─ .litertlm ─► LiteRT-LM   ← preferred, tested working
         │     fp16 bundle → GPU · int8 bundle → CPU
         └─ GGUF ─────► llama.cpp / mtmd (CPU)   ← alternative, see caveat
         OCR: · Table Recognition: · Formula Recognition: · Chart Recognition: · Seal Recognition:
   │
   ▼
Markdown in reading order → editable → .md with base64 figures
```

Feeding whole pages to the VLM is *not* the same thing and is measurably worse;
the layout stage is what lets a 0.9B model compete with much larger systems. The
reasoning behind every format, quantization and engine choice — including the
ones that were rejected — is written up in **[docs/RESEARCH.md](docs/RESEARCH.md)**.

### Which recognizer to use

**Use the LiteRT-LM bundle.** It is the path that has been measured working end to
end on a real device: on a Pixel 9 it initialises the GPU delegate in ~8 s, runs
layout in ~2 s, and reads a 7-region page in about a minute.

The llama.cpp/GGUF path is fully implemented and still selectable, but it is
**not currently reliable on device**: the vision encoder stalls and regions hit
the 60 s deadline with no output. A native self-test shows the ggml kernels
themselves are fast (~31 GFLOP/s), so the loss is elsewhere in the encoder
pipeline and is still open. It is kept because the format is portable and the
work is documented, not because it is recommended today. See
[docs/RESEARCH.md](docs/RESEARCH.md) for the measurements.

## Features

* **Three inputs** on the home screen: photo picker (multi-select), camera app
  hand-off, and PDF/DjVu documents.
* **A layout editor**, not just a result pane:
  * every page is a tab from the start, and tabs are reordered by dragging their
    labels;
  * each detected region is a row with a checkbox, a drag handle and a remove
    cross; press and drag to reorder, and the drag stays live until you lift your
    finger;
  * tap a row to zoom the preview to that region and bring it to the top of the
    screen; tap a box to include or skip it;
  * long-press a box or a row to change its type — all 25 detector classes are
    offered, so a misread table can be re-run as a formula;
  * rows show a snippet of what was actually read, and ticking an unread region
    queues it without interrupting the run in flight.
* **Rendered Markdown** with real tables (OTSL and HTML both normalised), typeset
  LaTeX — block `$$…$$` *and* inline `$…$` — and inline figures.
* **A Markdown tab** for correcting the text by hand. Edits are kept; if a later
  layout change would discard them you get a confirmation dialog, and declining
  undoes the change.
* **Save** a single self-contained `.md` with every picture embedded as base64.
* **Bring your own weights** through the Storage Access Framework. Nothing is
  downloaded by the app, and the grant persists across restarts.
* **Material 3** throughout, with dynamic colour, light/dark themes and
  edge-to-edge layout.

## Privacy

The app declares **no `INTERNET` permission**, so it cannot open a network socket
at all — this is enforced in CI against the merged manifest. No camera permission
(the system camera app does the work), no storage permission, no accounts, no
analytics, no ads.

## Requirements

* arm64-v8a device, Android 8.0 (API 26) or newer.
* Model files, depending on the recognizer you pick:

  | Recognizer | Files | Total download |
  | --- | --- | --- |
  | LiteRT-LM fp16 (GPU, recommended) | bundle 1.39 GB + layout 130 MB | ≈ **1.52 GB** |
  | LiteRT-LM int8 (CPU) | bundle 1.04 GB + layout 130 MB | ≈ **1.17 GB** |
  | llama.cpp GGUF | decoder 300 MB + tower 882 MB + layout 130 MB | ≈ **1.31 GB** |

* The same amount again in free space for the app's working copies (see
  [docs/MODELS.md](docs/MODELS.md#working-copies-why-the-app-needs-a-second-copy));
  reclaimable in Settings.
* 6 GB RAM recommended. With *Keep models in memory* on, the resident models take
  up to about **2 GB** with the fp16 bundle, roughly 1.2 GB with int8 or GGUF.
* Patience: recognition runs region by region. The app shows live progress and
  real timings, and keeps the screen awake while working.

## Getting started

1. Install the APK from [Releases](https://github.com/dm1sh/cycloptics/releases)
   (or F-Droid once accepted).
2. Download the **layout model** and **one recognizer**. The Models screen has a
   *Download page* button for each, or use these directly:

   | Slot | File | Size |
   | --- | --- | --- |
   | Layout — **V4, recommended** | [`inference.onnx`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/blob/main/inference.onnx) | 137 MB |
   | Layout — V3, also supported | [`inference.onnx`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/blob/main/inference.onnx) | 130 MB |
   | Recognizer bundle — **1.8 fp16, GPU, recommended** | [`PaddleOCR-VL-1.8.litertlm`](https://github.com/dm1sh/cycloptics/releases/tag/model-paddleocr-vl-1.8) | 1.39 GB |
   | Recognizer bundle — 1.8 int8, CPU, experimental | [`PaddleOCR-VL-1.8_decoder_int8.litertlm`](https://github.com/dm1sh/cycloptics/releases/tag/model-paddleocr-vl-1.8) | 1.04 GB |
   | Recognizer bundle — 1.6 fp16, GPU, upstream | [`PaddleOCR-VL-1.6.litertlm`](https://huggingface.co/litert-community/PaddleOCR-VL-1.6/blob/main/PaddleOCR-VL-1.6.litertlm) | 1.39 GB |
   | Recognizer bundle — 1.6 int8, CPU, upstream | [`PaddleOCR-VL-1.6_decoder_int8.litertlm`](https://huggingface.co/litert-community/PaddleOCR-VL-1.6/blob/main/PaddleOCR-VL-1.6_decoder_int8.litertlm) | 1.04 GB |

   A single `.litertlm` carries decoder, vision tower and tokenizer, so that is
   **two files total**. The GGUF alternative needs three; it is listed in
   **[docs/MODELS.md](docs/MODELS.md)** with the other quantizations.
3. Open **Models** and grant access to each file. The app reads the file headers:
   it tells a vision tower from a decoder, and reads the bundle's decoder section
   to decide int8 (CPU) or fp16 (GPU). There is no backend switch in Settings —
   the backend follows from the file you picked, and renaming it changes nothing.
   If the GPU delegate cannot start, the app retries on CPU and says so.
4. Pick an input on the home screen.

## Settings

CPU threads · context window · max new tokens per region · vision token budget ·
NNAPI for layout · keep models in memory · flash attention · interruptible
encoder · layout score threshold · page raster size · drop headers/footers/page
numbers · embed figures as base64 · dynamic colour.

## Building

```bash
git clone --recursive https://github.com/dm1sh/cycloptics.git
cd cycloptics
./gradlew :app:assembleDebug
```

Needs JDK 17, Android SDK 36, NDK `28.2.13676358` and CMake `3.22.1`. Toolchain:
Gradle 8.14.3, AGP 8.13.2, Kotlin 2.4.0, Compose BOM 2026.06.01. The native
dependencies are pinned submodules:

| Dependency | Pin | Licence |
| --- | --- | --- |
| llama.cpp | `b12621` (`e50c254`) | MIT |
| DjVuLibre | `release.3.5.30` (`03e6abd`) | GPL-2.0-or-later |

Only `arm64-v8a` is built by default. For an emulator:

```bash
./gradlew :app:assembleDebug -Pcycloptics.abis=arm64-v8a,x86_64
```

Vulkan is off by default; `-Pcycloptics.vulkan=ON` enables ggml's Vulkan backend.

The pure-Kotlin logic is checked on the host, with no Android SDK needed:

```bash
kotlinc app/src/main/java/org/cycloptics/app/engine/LayoutSelection.kt \
        app/src/main/java/org/cycloptics/app/markdown/InlineMath.kt \
        tests/layout_selection_check.kt -include-runtime -d /tmp/layout.jar
java -jar /tmp/layout.jar
```

The PP-DocLayoutV4 decode and its preprocessing are checked the same way, against
fixtures generated from the official ONNX export:

```bash
kotlinc app/src/main/java/org/cycloptics/app/engine/LayoutSelection.kt \
        app/src/main/java/org/cycloptics/app/engine/LayoutV4Decode.kt \
        tests/layout_v4_check.kt -include-runtime -d /tmp/v4.jar
java -jar /tmp/v4.jar tests/fixtures/layout_v4
```

CI runs **1386 assertions** this way (102 selection/maths + 27 OTSL table +
1241 V4 decode + 16 preprocessing) before it builds anything.

## Converting the model

`.github/workflows/convert-model.yml` converts `PaddlePaddle/PaddleOCR-VL-1.8`
into a `.litertlm` bundle and publishes it to a GitHub Release. It is
**manual-dispatch only** — Actions → Convert model → Run workflow — because it is
a long, heavy job that produces a multi-gigabyte artefact.

The recipe is a reimplementation of
[john-rocky/hf-to-litertlm](https://github.com/john-rocky/hf-to-litertlm), which
is how the upstream 1.6 bundle was built. Every stage is gated: the decoder
rewrite must match the original logits, the vision rewrite must correlate above
0.999 with no Flex ops, and the finished bundle must actually transcribe a test
page through `litert-lm run` — a file that merely loads is not a pass.

**[conversion/README.md](conversion/README.md)** documents the five stages, the
version pins and why each one is load-bearing, and how to test the whole pipeline
in 1.5 GB of RAM with a tiny random-weight fixture.

## Continuous integration

`.github/workflows/build.yml` runs a compliance gate, then builds APKs signed
with the project key held in repository secrets:

* **branch push / pull request** → debug APK only;
* **`v*` tag push** → release APK only, published as a GitHub release.

The variants are mutually exclusive. A tag points at a commit whose debug APK
was already built when that commit landed on `main`, so the tag run does not
rebuild it. A release APK is never produced for an ordinary push. See
**[docs/SIGNING.md](docs/SIGNING.md)**.

## F-Droid

Cycloptics is written to be accepted by F-Droid: GPL-3.0-or-later, no committed
binaries, native code built from pinned submodules, trusted Maven repositories
only, Fastlane metadata, and a build recipe in `fdroid/`. The reviewer-facing
argument — including the ONNX Runtime telemetry question and the November 2026
upstream repository removal — is in **[docs/FDROID.md](docs/FDROID.md)**.

```bash
python3 scripts/verify_foss.py     # the same gate CI runs
```

## Licence

GPL-3.0-or-later. Model weights are Apache-2.0 and are **not** distributed with
the app. Component licences are listed in the app's About screen, each as a link.
