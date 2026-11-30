#!/usr/bin/env python3
"""Print the flags the native build actually used.

Companion to check_native_opt.py: that one inspects the result, this one inspects
the cause. A first attempt at forcing -O2 rewrote CMAKE_<LANG>_FLAGS_DEBUG and
silently did nothing, because the NDK's toolchain file does not define those
variables. Having the real command line in the CI log makes that class of
mistake obvious instead of something to infer from a disassembly.

Usage:
    python3 scripts/report_native_flags.py [app/.cxx]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# The ARM kernels live in ggml-cpu/arch/arm/, and -march is attached to the
# ggml-cpu target. ggml-quants.c and ggml.c belong to the base ggml target and
# legitimately have no -march, so printing only those two is misleading.
WANTED = (
    "ggml-cpu/arch/arm/quants.c",
    "ggml-cpu/arch/arm/repack.cpp",
    "ggml-cpu/quants.c",
    "ggml-cpu/repack.cpp",
    "ggml-cpu/llamafile/sgemm.cpp",
    "ggml-cpu/ops.cpp",
    "ggml-cpu.c",
    "vlm_jni.cpp",
)
FLAG = re.compile(r"^(-O\S*|-g\d*|-DNDEBUG|-fno-omit-frame-pointer|-march=\S*)$")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "app/.cxx")
    if not root.exists():
        print(f"no native build directory at {root}")
        return 0

    caches = sorted(root.rglob("CMakeCache.txt"))
    if not caches:
        print(f"no CMakeCache.txt under {root}")
    for cache in caches[:1]:
        print(f"--- {cache}")
        for line in cache.read_text(errors="replace").splitlines():
            if re.match(r"^CMAKE_(C|CXX)_FLAGS(_DEBUG|_RELWITHDEBINFO)?:", line) or \
               line.startswith("CMAKE_BUILD_TYPE:"):
                print("   ", line)

    commands = sorted(root.rglob("compile_commands.json"))
    if not commands:
        print(f"no compile_commands.json under {root}")
        return 0

    for path in commands[:1]:
        print(f"--- {path}")
        try:
            entries = json.loads(path.read_text())
        except (ValueError, OSError) as exc:
            print("    unreadable:", exc)
            return 0
        for want in WANTED:
            for entry in entries:
                if entry.get("file", "").endswith(want):
                    cmd = entry.get("command")
                    tokens = cmd.split() if cmd else entry.get("arguments", [])
                    flags = [t for t in tokens if FLAG.match(t)]
                    print(f"    {want}: {' '.join(flags) or '(no optimisation flag)'}")
                    break
    return 0


if __name__ == "__main__":
    sys.exit(main())
