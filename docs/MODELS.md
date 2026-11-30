# Getting the models

Cycloptics does not download anything. Get these three files with a browser, a
download manager, or by copying them from a computer, then use **Models** in the
app to grant access to each one. The grant is persistable, so you only do it once.

All weights are Apache-2.0.

## Quick links — the tested combination

These three files are verified to load and run together. Download them, then
pick each one in **Models**. The same links are buttons in the app.

| Slot | File | Size | Download page |
| --- | --- | --- | --- |
| Layout model | `inference.onnx` | 130.5 MB | [PP-DocLayoutV3_onnx](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/blob/main/inference.onnx) |
| Recognizer decoder | `paddleocr-vl-1-6-Q4_K_M.gguf` | 300.2 MB | [PaddleOCR-VL-1.6-GGUF (quants)](https://huggingface.co/moonbox-dev/PaddleOCR-VL-1.6-GGUF/blob/main/paddleocr-vl-1-6-Q4_K_M.gguf) |
| Vision tower | `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` | 881.8 MB | [PaddleOCR-VL-1.6-GGUF (official)](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/blob/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf) |

Total download ≈ **1.31 GB**. Direct download links (append `?download=true` on
the `resolve/` URL) are what the app's **Copy link** button puts on the clipboard:

```
https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/main/inference.onnx?download=true
https://huggingface.co/moonbox-dev/PaddleOCR-VL-1.6-GGUF/resolve/main/paddleocr-vl-1-6-Q4_K_M.gguf?download=true
https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf?download=true
```

## Working copies (why the app needs ~1.31 GB of free space)

ONNX Runtime and llama.cpp both open models by **path**. A SAF grant gives the
app a file descriptor, not path access, and passing `/proc/self/fd/<n>` does not
work: that symlink resolves to the underlying file, so `open()` re-checks
permissions on the real inode and fails with `EACCES`. ORT reports this as
`Load model from /proc/self/fd/128 failed: system error number 13`.

So on first use Cycloptics copies each picked file into its own cache and passes
that path to the engine. The copy is local, made once per file, keyed by URI and
size, and reused on every later run. Your originals are never modified. Reclaim
the space with **Settings › Storage › Clear prepared copies**; the copies are
rebuilt the next time you run OCR.

## 1. Layout model — PP-DocLayoutV3

Repository: `PaddlePaddle/PP-DocLayoutV3_onnx`
File: `inference.onnx` — **130.5 MB**

```
https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/main/inference.onnx
```

Rename it to something recognisable, e.g. `pp-doclayoutv3.onnx`. The app reads the
graph's own input/output signature, so an INT8 variant produced by
`scripts/quantize_layout.py` works too.

## 2. Recognizer decoder — PaddleOCR-VL-1.6

Repository: `moonbox-dev/PaddleOCR-VL-1.6-GGUF`

| File | Size | When to pick it |
| --- | --- | --- |
| `paddleocr-vl-1-6-Q4_K_M.gguf` | 300.2 MB | **default** — best size/quality balance |
| `paddleocr-vl-1-6-Q5_K_M.gguf` | 341.5 MB | a little safer on dense tables |
| `paddleocr-vl-1-6-Q6_K.gguf` | 385.3 MB | quality profile |
| `paddleocr-vl-1-6-Q8_0.gguf` | 498.3 MB | reference / debugging |

```
https://huggingface.co/moonbox-dev/PaddleOCR-VL-1.6-GGUF/resolve/main/paddleocr-vl-1-6-Q4_K_M.gguf
```

The official `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` repo also works, but it only
publishes BF16 (935.8 MB), which is three times larger for no practical gain on a
phone.

## 3. Vision tower — mmproj

**This file is mandatory.** A decoder GGUF on its own cannot see images.

| File | Size | Source |
| --- | --- | --- |
| `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` | 881.8 MB | `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` — **recommended** |
| `mmproj-paddleocr-vl-1-6-F16.gguf` | 880.4 MB | `moonbox-dev/PaddleOCR-VL-1.6-GGUF` — equivalent |
| Q8_0 mmproj | ≈470 MB | not published; build it yourself, see below |

```
https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF/resolve/main/PaddleOCR-VL-1.6-GGUF-mmproj.gguf?download=true
```

Neither repo publishes a quantized tower, so out of the box this is the one file
you cannot make smaller.

### Optional: making a Q8_0 vision tower

Both repos keep the tower at F16 for every decoder precision. If you need the
space back, quantizing it is one local command — this is entirely optional and
not a profile the app assumes. On a computer with llama.cpp built:

```bash
llama-quantize \
  mmproj-paddleocr-vl-1-6-F16.gguf \
  mmproj-paddleocr-vl-1-6-Q8_0.gguf \
  Q8_0
```

Copy the result to the phone and select it in the vision-tower slot. Q8_0 on the
encoder is close to lossless in practice and halves the largest file, at some
risk to small text and CJK.

## Profiles

Totals include the 130.5 MB layout model, and assume the published F16 tower.

| Profile | Decoder | Tower | Total | Device |
| --- | --- | --- | --- | --- |
| Balanced (default) | Q4_K_M 300 MB | F16 882 MB | ≈1.31 GB | 6 GB RAM+ |
| Better | Q5_K_M 342 MB | F16 882 MB | ≈1.35 GB | 6 GB RAM+ |
| Best | Q6_K 385 MB | F16 882 MB | ≈1.40 GB | 8 GB RAM |
| Reference | Q8_0 498 MB | F16 882 MB | ≈1.51 GB | 8 GB RAM+ |
| Self-built compact | Q4_K_M 300 MB | Q8_0 ≈470 MB | ≈0.90 GB | 4 GB RAM |

Why keep the tower at F16 when you can: it consumes raw pixels at native
resolution, and it is the component responsible for small text, formulas and CJK.
The decoder is doing constrained transcription of an already-legible crop and
tolerates 4-bit much better. See `docs/RESEARCH.md` §3.2.

## Troubleshooting

**"This looks like a vision tower (mmproj)"** — you put the mmproj in the decoder
slot. The app reads the GGUF header and tells the two apart.

**"This is not a GGUF file (bad magic)"** — the download is incomplete or you
picked an HTML error page. Check the file size against the table above.

**"Could not load the vision tower"** — the mmproj and decoder must come from the
same model version. Mixing a 1.5 tower with a 1.6 decoder is not supported.

**"system error number 13" / EACCES** — this was the `/proc/self/fd` bug described
above and is fixed by staging working copies. If you still see it, clear the
prepared copies in Settings and let them rebuild.

**"Not enough free space to prepare the model"** — the working copy needs room.
Free space, or clear the prepared copies in Settings.

**Lost access after moving files** — SAF grants are tied to the document, not the
path. If you move or rename a file, re-select it in Models.

**Out of memory** — use the compact profile, lower the context window in Settings,
and close other apps. A 1.2 GB model plus page bitmaps is a lot for a 4 GB phone.
