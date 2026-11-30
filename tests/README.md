# Host checks

These run on a workstation, not on the device. They exist so format and policy
decisions are made against real bytes rather than assumptions.

## `eval_cb_test.cpp` — llama.cpp cancellation policy

Replays `ggml_backend_sched_compute_splits()`'s eval-callback loop against the
checkpoint policy in `vlm_jni.cpp`, asserting that an uncancelled graph is
batched (few compute calls) and that a cancel or deadline stops promptly.

```
g++ -std=c++17 -O1 -o eval_cb_test tests/eval_cb_test.cpp && ./eval_cb_test
```

## `litertlm_header_*` — which PaddleOCR-VL bundle is this?

`litertlm_header_reference.py` is a small Python FlatBuffers reader for the
`.litertlm` header. `litertlm_header_check.kt` exercises the app's own
`LiteRtLmHeader` against the same files and asserts the detected variant.

Fetch only the headers (the weights are a gigabyte and are not needed):

```
for F in PaddleOCR-VL-1.6.litertlm PaddleOCR-VL-1.6_decoder_int8.litertlm; do
  curl -L -r 0-262143 \
    "https://huggingface.co/litert-community/PaddleOCR-VL-1.6/resolve/main/$F" \
    -o "head-$F"
done
python3 tests/litertlm_header_reference.py head-*.litertlm
```

The reader validates section offsets against the file length, so pad the
fixtures to their published sizes. `truncate` makes them sparse and costs no
disk:

```
cp head-PaddleOCR-VL-1.6.litertlm full-fp16.litertlm
cp head-PaddleOCR-VL-1.6_decoder_int8.litertlm full-int8.litertlm
truncate -s 1390542848 full-fp16.litertlm
truncate -s 1040351232 full-int8.litertlm

kotlinc app/src/main/java/org/cycloptics/app/engine/LiteRtLmHeader.kt \
        tests/litertlm_header_check.kt -include-runtime -d check.jar
java -jar check.jar full-fp16.litertlm full-int8.litertlm
```

Measured, and the basis of the detector:

| section | fp16 bundle | int8 bundle |
|---|---|---|
| `tf_lite_prefill_decode` | 725,540,096 B | 375,345,152 B |
| the other seven | identical | identical |

Both are format version 1.9.0 with a 1080-byte header, so detection reads about
a kilobyte regardless of which file the user renamed to what.
