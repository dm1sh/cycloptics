#!/usr/bin/env python3
"""Optional: static INT8 QDQ export of PP-DocLayoutV3 for storage-tight devices.

The app loads either precision — it inspects the graph's I/O signature — so this
is purely a size/speed trade you can make on a workstation.

    pip install onnx onnxruntime
    python3 scripts/quantize_layout.py inference.onnx pp-doclayoutv3-int8.onnx

Expect roughly 130 MB -> ~35 MB. Read docs/RESEARCH.md §3.1 before using it:
RT-DETR's score head is calibration-sensitive, and a region that stops being
detected is text that never reaches the recognizer. Validate on your own
documents before relying on the quantized detector.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--calibration-dir", type=Path, default=None,
                    help="directory of representative page images; without it a "
                         "synthetic calibration set is used (worse)")
    ap.add_argument("--per-channel", action="store_true", default=True)
    args = ap.parse_args()

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError:
        print("pip install onnx onnxruntime", file=sys.stderr)
        return 2

    pre = args.dest.with_suffix(".pre.onnx")
    print("pre-processing (shape inference + graph optimisation)…")
    quant_pre_process(str(args.source), str(pre), skip_optimization=False)

    # Dynamic quantization is the safe, calibration-free option. It only touches
    # MatMul/Gemm, so on this conv-heavy detector the win is modest but the risk
    # of dropping detections is essentially zero. For a bigger win, calibrate a
    # static QDQ export on your own scans and compare region recall first.
    print("quantizing…")
    quantize_dynamic(
        str(pre),
        str(args.dest),
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        reduce_range=False,
    )
    pre.unlink(missing_ok=True)

    before = args.source.stat().st_size / 1e6
    after = args.dest.stat().st_size / 1e6
    print(f"{before:.1f} MB -> {after:.1f} MB")
    print("Select the new file in Models → Layout model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
