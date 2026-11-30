# Cycloptics

Offline document OCR for Android. Photograph a page, open a PDF or a DjVu file,
and get clean Markdown — headings, tables, LaTeX formulas and figures — without a
single byte leaving the phone.

<p align="center"><img src="metadata/en-US/images/icon.png" width="128" alt="Cycloptics icon: one eye on a page"></p>

## What runs inside

The full **PaddleOCR-VL 1.6** pipeline, both stages, on device:

```
page bitmap
   │
   ├─ PP-DocLayoutV3 ─────── ONNX ──► ONNX Runtime (CPU)
   │     25 region classes + reading order, one forward pass
   │
   ├─ crop + task prompt per region
   │
   └─ PaddleOCR-VL-1.6-0.9B ─ GGUF ─► llama.cpp / mtmd (CPU)
         OCR: · Table Recognition: · Formula Recognition: · Chart Recognition: · Seal Recognition:
   │
   ▼
Markdown in reading order → editable → .md with base64 figures
```

Feeding whole pages to the VLM is *not* the same thing and is measurably worse;
the layout stage is what lets a 0.9B model compete with much larger systems. The
reasoning behind every format, quantization and engine choice — including the
ones that were rejected — is written up in **[docs/RESEARCH.md](docs/RESEARCH.md)**.

## Features

* **Three inputs** on the home screen: photo picker (multi-select), camera app
  hand-off, and PDF/DjVu documents.
* **Material 3** throughout, with dynamic colour, light/dark themes and
  edge-to-edge layout.
* **Rendered Markdown** with real tables, typeset LaTeX and inline figures, plus a
  Markdown tab for correcting the text by hand.
* **Save** a single self-contained `.md` with every picture embedded as base64.
* **Bring your own weights** through the Storage Access Framework. Nothing is
  downloaded by the app, and the grant persists across restarts.
* Tunable threads, context size, vision token budget, layout threshold and page
  raster size.

## Privacy

The app declares **no `INTERNET` permission**, so it cannot open a network socket
at all — this is enforced in CI against the merged manifest. No camera permission
(the system camera app does the work), no storage permission, no accounts, no
analytics, no ads.

## Requirements

* arm64-v8a device, Android 8.0 (API 26) or newer.
* ~1.31 GB of model files for the balanced profile.
* Another ~1.31 GB free for the app's working copies of those files (see
  [docs/MODELS.md](docs/MODELS.md#working-copies-why-the-app-needs-131-gb-of-free-space));
  reclaimable in Settings.
* 6 GB RAM recommended.
* Patience: recognition is CPU-bound and runs region by region. The app shows
  live progress and real timings, and keeps the screen awake while working.

## Getting started

1. Install the APK (from Releases, or F-Droid once accepted).
2. Download the three model files. The **Models** screen has a *Download page*
   button for each, or use these directly:

   | Slot | File | Size |
   | --- | --- | --- |
   | Layout | [`inference.onnx`](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/blob/main/inference.onnx) | 130.5 MB |
   | Decoder | [`paddleocr-vl-1-6-Q4_K_M.gguf`](https://huggingface.co/moonbox-dev/PaddleOCR-VL-1.6-GGUF/blob/main/paddleocr-vl-1-6-Q4_K_M.gguf) | 300.2 MB |
   | Vision tower | [`PaddleOCR-VL-1.6-GGUF-mmproj.gguf`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/blob/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf) | 881.8 MB |

   More detail, alternatives and troubleshooting: **[docs/MODELS.md](docs/MODELS.md)**.
3. Open **Models** and grant access to each file. The app probes the GGUF headers
   and warns you if you put the vision tower in the decoder slot.
4. Pick an input on the home screen.

## Building

```bash
git clone --recursive https://github.com/dm1sh/cycloptics.git
cd cycloptics
./gradlew :app:assembleDebug
```

Needs JDK 17, Android SDK 36, NDK `28.2.13676358` and CMake `3.22.1`. The native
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

## Continuous integration

`.github/workflows/build.yml` runs a compliance gate, then builds APKs signed
with the project key held in repository secrets:

* **branch push / pull request** → debug APK only;
* **`v*` tag push** → release APK only, published as a GitHub release.

The variants are mutually exclusive. A tag points at a commit whose debug APK
was already built when that commit landed on `main`, so the tag run does not
rebuild it. A release APK is never produced for an ordinary push. See **[docs/SIGNING.md](docs/SIGNING.md)**.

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
the app.
