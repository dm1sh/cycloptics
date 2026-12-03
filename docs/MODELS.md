# Getting the models

Cycloptics does not download anything. Get the files with a browser, a download
manager, or by copying them from a computer, then use **Models** in the app to
grant access to each one. The grant is persistable, so you only do it once.

All weights are Apache-2.0.

You need **the layout model** plus **one recognizer**. There are two recognizer
formats; pick one, not both.

## Quick links — the current combination

Download these, then pick each one in **Models**. The same links are buttons in
the app.

What has actually been verified, so you know what you are getting:

- **PP-DocLayoutV4** is checked against PaddleX's own post-process on real ONNX
  outputs — 736 decode assertions and an end-to-end run of the shipped Kotlin
  analyzer through ONNX Runtime, matching the reference exactly on every test
  page. Preprocessing matches Pillow's bicubic to 5e-10.
- **PaddleOCR-VL-1.6 + LiteRT-LM** is the combination verified on a real device.
- **PaddleOCR-VL-1.8** has been converted and run. The published bundle
  transcribes the reference paragraph verbatim — "Revenue increased by 18.4% to
  $2,315 million in Q2 2026…" through to the contact line — returns OTSL table
  tokens for `Table Recognition:` and LaTeX for `Formula Recognition:`. Vision
  export correlation 0.99999999991 with zero Flex or custom ops. The measured
  numbers ship with the release as `smoke_test.json` and `vision_result.json`.
  It has not yet been run on a physical phone; the 1.6 bundle has.

| Slot | File | Size | Download page |
| --- | --- | --- | --- |
| Layout model | `inference.onnx` | 137 MB | [PP-DocLayoutV4_onnx](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/blob/main/inference.onnx) |
| Recognizer bundle (LiteRT-LM), fp16 | `PaddleOCR-VL-1.8.litertlm` | 1.39 GB | [this repo's releases](https://github.com/dm1sh/cycloptics/releases/tag/model-paddleocr-vl-1.8) |

Total download ≈ **1.53 GB**. A `.litertlm` bundle carries the decoder, the vision
tower and the tokenizer in one file, so there is no separate mmproj to get wrong.

Direct download links (what the app's **Copy link** button puts on the clipboard):

```
https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/main/inference.onnx?download=true
https://github.com/dm1sh/cycloptics/releases/download/model-paddleocr-vl-1.8/PaddleOCR-VL-1.8.litertlm
```

The 1.8 bundle is produced by this project's own **Convert model** workflow from
`PaddlePaddle/PaddleOCR-VL-1.8`; see [conversion/README.md](../conversion/README.md).
The 1.8 bundle is 1,390,158,016 bytes. The upstream 1.6 bundles below load
through exactly the same path and remain a working alternative.

## 1. Layout model — PP-DocLayoutV4 (or V3)

Repository: `PaddlePaddle/PP-DocLayoutV4_onnx`
File: `inference.onnx` — **137 MB** (136,864,450 bytes)

```
https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/resolve/main/inference.onnx
```

V4 is the layout stage of PaddleOCR-VL-1.8. It keeps V3's 25 classes and its
800×800 input, but predicts a **quad** per element and derives the reading order
from two relation matrices instead of emitting an order column. On OmniDocBench
the 1.6 → 1.8 pairing moves 96.33 → 97.44 overall and cuts the reading-order edit
distance from 0.1345 to 0.0635.

**Both generations work.** The analyzer detects which one it has from the output
shapes on the first run, so the file name does not matter and a renamed download
is fine. An INT8 variant from `scripts/quantize_layout.py` also works.

V3 remains available at `PaddlePaddle/PP-DocLayoutV3_onnx` (130 MB) and is still
fully supported.

This file is needed for **both** recognizer formats. It runs on ONNX Runtime, on
the CPU, with NNAPI optional in Settings.

## 2. Recognizer, preferred — LiteRT-LM bundle

**1.8**, converted by this repository (tag `model-paddleocr-vl-1.8`):

| File | Size | Backend | When to pick it |
| --- | --- | --- | --- |
| `PaddleOCR-VL-1.8.litertlm` | 1.39 GB | **GPU** | **recommended** — fp16 decoder, the proven recipe |
| `PaddleOCR-VL-1.8_decoder_int8.litertlm` | 1.04 GB | CPU | experimental; published as a pre-release |

```
https://github.com/dm1sh/cycloptics/releases/download/model-paddleocr-vl-1.8/PaddleOCR-VL-1.8.litertlm
https://github.com/dm1sh/cycloptics/releases/download/model-paddleocr-vl-1.8/PaddleOCR-VL-1.8_decoder_int8.litertlm
```

The int8 decoder is marked experimental for a reason: upstream reports that
low-bit quantization of this 0.36B decoder can corrupt transcription even though
the file loads, and that int8 weights with float compute deadlock the runtime.
The conversion workflow gates int8 on a runtime smoke test rather than on the
file existing, but it has no teacher-forced parity check.

**1.6**, the upstream build, still works and needs no conversion:

| File | Size | Backend |
| --- | --- | --- |
| `PaddleOCR-VL-1.6.litertlm` | 1.39 GB | **GPU** |
| `PaddleOCR-VL-1.6_decoder_int8.litertlm` | 1.04 GB | CPU |

```
https://huggingface.co/litert-community/PaddleOCR-VL-1.6/resolve/main/PaddleOCR-VL-1.6.litertlm?download=true
https://huggingface.co/litert-community/PaddleOCR-VL-1.6/resolve/main/PaddleOCR-VL-1.6_decoder_int8.litertlm?download=true
```

Pick **one** of them in the *Recognizer bundle (LiteRT-LM)* slot. When a bundle is
present the app uses LiteRT-LM and ignores the GGUF slots.

### How the backend is chosen

There is no GPU/CPU switch in Settings, because the choice is a property of the
file. The app parses the `.litertlm` header, finds the **decoder section** and
measures it:

* decoder section **< 550 MB** → int8 → **CPU**
* decoder section **≥ 550 MB** → fp16 → **GPU**

The threshold sits midway between the measured int8 (~375 MB) and fp16 (~726 MB)
decoder sections. Note this is the section *inside* the bundle, not the size of
the file on disk. If the header cannot be parsed the app says so and runs on CPU.

Renaming the file does not confuse it. If the GPU delegate fails to initialise —
which happens on some SoCs — the app retries the same bundle on CPU and reports
the fallback rather than failing the run.

### Version compatibility

The model card states these bundles were run on LiteRT-LM 0.19.0–0.19.2. The app
pins **0.19.1**; 0.16.0 produced degenerate CPU output. If you build against a
different LiteRT-LM version, re-test before trusting the output.

## 3. Recognizer, alternative — GGUF (llama.cpp)

> **Caveat.** This path is implemented and selectable, but it is not currently
> reliable on device: the vision encoder stalls and regions reach the 60 s
> deadline with no output. A native self-test shows the ggml kernels are fast
> (~31 GFLOP/s), so the bottleneck is elsewhere in the encoder pipeline and is
> still open. Use the LiteRT-LM bundle above unless you specifically want to work
> on this. See `docs/RESEARCH.md`.

Three files are needed: the layout model above, plus a decoder and a vision tower.

### Decoder

Repository: `prithivMLmods/PaddleOCR-VL-1.8-GGUF`

| File | Size | When to pick it |
| --- | --- | --- |
| `paddleocr-vl-1-6-Q4_K_M.gguf` | 300 MB | **default** — best size/quality balance |
| `paddleocr-vl-1-6-Q5_K_M.gguf` | 342 MB | a little safer on dense tables |
| `paddleocr-vl-1-6-Q6_K.gguf` | 385 MB | quality profile |
| `paddleocr-vl-1-6-Q8_0.gguf` | 498 MB | reference / debugging |

```
https://huggingface.co/prithivMLmods/PaddleOCR-VL-1.8-GGUF/resolve/main/PaddleOCR-VL-1.8.Q4_K_M.gguf?download=true
```

The official `PaddlePaddle/PaddleOCR-VL-1.8-GGUF` repo also works, but it only
publishes BF16 (936 MB), which is three times larger for no practical gain on a
phone.

### Vision tower (mmproj)

**Mandatory for this path.** A decoder GGUF on its own cannot see images.

| File | Size | Source |
| --- | --- | --- |
| `PaddleOCR-VL-1.8-GGUF-mmproj.gguf` | 882 MB | `PaddlePaddle/PaddleOCR-VL-1.8-GGUF` — **recommended** |
| `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` | 882 MB | `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` — for a 1.6 decoder |
| Q8_0 mmproj | ≈470 MB | not published; build it yourself, see below |

```
https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF/resolve/main/PaddleOCR-VL-1.8-GGUF-mmproj.gguf?download=true
```

Neither repo publishes a quantized tower, so out of the box this is the one file
you cannot make smaller.

#### Optional: making a Q8_0 vision tower

Both repos keep the tower at F16 for every decoder precision. If you need the
space back, quantizing it is one local command — entirely optional, and not a
profile the app assumes. On a computer with llama.cpp built:

```bash
llama-quantize \
  mmproj-paddleocr-vl-1-6-F16.gguf \
  mmproj-paddleocr-vl-1-6-Q8_0.gguf \
  Q8_0
```

Copy the result to the phone and select it in the vision-tower slot. Q8_0 on the
encoder is close to lossless in practice and halves the largest file, at some
risk to small text and CJK.

Why keep the tower at F16 when you can: it consumes raw pixels at native
resolution, and it is the component responsible for small text, formulas and CJK.
The decoder is doing constrained transcription of an already-legible crop and
tolerates 4-bit much better. See `docs/RESEARCH.md` §3.2.

## Profiles

Totals include the 130 MB layout model. "Working copies" is the extra free space
the app needs, explained below.

| Profile | Recognizer | Total | Backend | Device |
| --- | --- | --- | --- | --- |
| **LiteRT-LM fp16 (recommended)** | 1.39 GB bundle | ≈**1.52 GB** | GPU | 6 GB RAM+ |
| LiteRT-LM int8 | 1.04 GB bundle | ≈**1.17 GB** | CPU | 6 GB RAM+ |
| GGUF balanced | Q4_K_M 300 MB + F16 882 MB | ≈1.31 GB | CPU | 6 GB RAM+ |
| GGUF better | Q5_K_M 342 MB + F16 882 MB | ≈1.35 GB | CPU | 6 GB RAM+ |
| GGUF best | Q6_K 385 MB + F16 882 MB | ≈1.40 GB | CPU | 8 GB RAM |
| GGUF reference | Q8_0 498 MB + F16 882 MB | ≈1.51 GB | CPU | 8 GB RAM+ |
| GGUF self-built compact | Q4_K_M 300 MB + Q8_0 ≈470 MB | ≈0.90 GB | CPU | 4 GB RAM |

With **Keep models in memory** enabled the resident models occupy up to about
**2 GB** for the fp16 bundle, roughly 1.2 GB for int8 or the GGUF pair. Turn it off
to release them between documents, at the cost of reloading next time.

## Working copies (why the app needs a second copy)

ONNX Runtime, llama.cpp and LiteRT-LM all open models by **path**. A SAF grant
gives the app a file descriptor, not path access, and passing `/proc/self/fd/<n>`
does not work: that symlink resolves to the underlying file, so `open()`
re-checks permissions on the real inode and fails with `EACCES`. ORT reports this
as `Load model from /proc/self/fd/128 failed: system error number 13`.

So on first use Cycloptics copies each picked file into its own cache and passes
that path to the engine. The copy is local, made once per file, keyed by URI and
size, and reused on every later run. Your originals are never modified. Reclaim
the space with **Settings › Storage › Clear prepared copies**; the copies are
rebuilt the next time you run OCR.

Budget roughly the same amount again as your download: ~1.52 GB for the fp16
profile, ~1.17 GB for int8.

## Troubleshooting

**"This is not a .litertlm bundle"** — you picked something else in the bundle
slot. The app checks the bundle header, not the file extension.

**"Could not tell whether this bundle is int8 or fp16"** — the header's decoder
section could not be measured. The app runs it on CPU, which is always safe.

**GPU delegate failed / it fell back to CPU** — expected on some SoCs. The run
continues on CPU and the notice tells you. The fp16 bundle still works, just
slower.

**"This looks like a vision tower (mmproj)"** — you put the mmproj in the GGUF
decoder slot. The app reads the GGUF header and tells the two apart.

**"This is not a GGUF file (bad magic)"** — the download is incomplete or you
picked an HTML error page. Check the file size against the tables above.

**"Could not load the vision tower"** — the mmproj and decoder must come from the
same model version. Mixing a 1.6 tower with a 1.8 decoder is not supported.

**"system error number 13" / EACCES** — the `/proc/self/fd` bug described above,
fixed by staging working copies. If you still see it, clear the prepared copies
in Settings and let them rebuild.

**"Not enough free space to prepare the model"** — the working copy needs room.
Free space, or clear the prepared copies in Settings.

**Lost access after moving files** — SAF grants are tied to the document, not the
path. If you move or rename a file, re-select it in Models.

**A region finishes with no text** — on the GGUF path this is the open encoder
stall described above; switch to the LiteRT-LM bundle. On LiteRT-LM it means the
region hit the 60 s deadline; failed regions are retryable, so tick the region
again to re-queue it.

**Out of memory** — use the int8 bundle, turn off *Keep models in memory*, lower
the context window in Settings, and close other apps.
