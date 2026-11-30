# Getting the models

Cycloptics does not download anything. Get these three files with a browser, a
download manager, or by copying them from a computer, then use **Models** in the
app to grant access to each one. The grant is persistable, so you only do it once.

All weights are Apache-2.0.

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
| `mmproj-paddleocr-vl-1-6-F16.gguf` | 880.4 MB | `moonbox-dev/PaddleOCR-VL-1.6-GGUF` |
| `PaddleOCR-VL-1.6-GGUF-mmproj.gguf` (BF16) | 881.8 MB | `PaddlePaddle/PaddleOCR-VL-1.6-GGUF` |
| Q8_0 mmproj | ≈470 MB | build it yourself, see below |

```
https://huggingface.co/moonbox-dev/PaddleOCR-VL-1.6-GGUF/resolve/main/mmproj-paddleocr-vl-1-6-F16.gguf
```

### Making a Q8_0 vision tower (compact profile)

The published repos keep the tower at F16 for every decoder precision, so the
compact profile needs one local command. On a computer with llama.cpp built:

```bash
llama-quantize \
  mmproj-paddleocr-vl-1-6-F16.gguf \
  mmproj-paddleocr-vl-1-6-Q8_0.gguf \
  Q8_0
```

Copy the result to the phone and select it in the vision-tower slot. Q8_0 on the
encoder is close to lossless in practice and halves the largest file.

## Profiles

| Profile | Decoder | Tower | Total | Device |
| --- | --- | --- | --- | --- |
| Balanced | Q4_K_M | F16 | ≈1.18 GB | 6 GB RAM+ |
| Compact | Q4_K_M | Q8_0 | ≈0.77 GB | 4 GB RAM |
| Quality | Q6_K | F16 | ≈1.27 GB | 8 GB RAM |
| Reference | Q8_0 | F16 | ≈1.38 GB | 8 GB RAM+ |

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

**Lost access after moving files** — SAF grants are tied to the document, not the
path. If you move or rename a file, re-select it in Models.

**Out of memory** — use the compact profile, lower the context window in Settings,
and close other apps. A 1.2 GB model plus page bitmaps is a lot for a 4 GB phone.
