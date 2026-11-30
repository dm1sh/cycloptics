#!/usr/bin/env python3
"""Fail if the native library in an APK was compiled without optimisation.

AGP maps a debuggable variant to CMAKE_BUILD_TYPE=Debug and leaves
CMAKE_<LANG>_FLAGS_DEBUG empty, so no -O flag reaches the compiler and clang's
default -O0 applies. ggml then builds unvectorised, stack-spilled kernels and
recognition becomes ~100x slower while still looking CPU-bound. Because the debug
APK is what gets installed on a test device, that regression is invisible in
normal review and only shows up as "the model is slow".

The check is structural, so it does not depend on symbol names surviving R8 or
strip. Two signals separate -O0 from -O2/-O3 clearly:

  * stack-frame density: at -O0 nearly every function needs a frame; at -O2
    most do not.
  * vector arithmetic density: -O0 disables auto-vectorisation, so FMLA/SDOT
    almost disappear from the floating-point kernels.

Measured on arm64-v8a libcycloptics.so:

                    insns      fmla   frames   frames/1k   vec/1k
  before  (-O0)   2,874,975      132   64,611       22.47     1.10
  after   (-O2)   1,396,569    1,613    3,604        2.58     7.27
  release (-O3)   1,382,345    1,643    3,593        2.60     7.63

Usage:
    python3 scripts/check_native_opt.py app-debug.apk
    python3 scripts/check_native_opt.py libcycloptics.so
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import zipfile
from collections import Counter
from pathlib import Path

# Well inside the gap between the two measured populations, with room for
# unrelated code changes to move the ratios.
MAX_FRAMES_PER_1K = 8.0
MIN_VEC_PER_1K = 3.0
MIN_INSNS = 200_000

VEC_ARITH = {
    "fmla", "fmls", "fmul", "fadd", "fsub", "sdot", "udot",
    "smmla", "ummla", "usmmla", "summla", "fmopa", "bfmmla",
}


def elf_text(blob: bytes) -> tuple[bytes, int]:
    """Return (.text bytes, virtual address) from an ELF64 little-endian file."""
    if blob[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    if blob[4] != 2 or blob[5] != 1:
        raise ValueError("expected ELF64 little-endian")
    shoff = struct.unpack_from("<Q", blob, 0x28)[0]
    entsize = struct.unpack_from("<H", blob, 0x3A)[0]
    count = struct.unpack_from("<H", blob, 0x3C)[0]
    strindex = struct.unpack_from("<H", blob, 0x3E)[0]
    headers = [
        struct.unpack_from("<IIQQQQ", blob, shoff + i * entsize)
        for i in range(count)
    ]
    strtab = headers[strindex][4]
    for header in headers:
        end = blob.index(b"\0", strtab + header[0])
        name = blob[strtab + header[0]:end].decode("utf-8", "replace")
        if name == ".text":
            return blob[header[4]:header[4] + header[5]], header[3]
    raise ValueError("no .text section")


def library_from_apk(path: Path, member: str) -> bytes:
    with zipfile.ZipFile(path) as apk:
        names = [n for n in apk.namelist() if n.endswith("/" + member)]
        if not names:
            raise ValueError(f"{member} not found in {path.name}")
        if len(names) > 1:
            raise ValueError(f"ambiguous {member}: {names}")
        return apk.read(names[0])


def profile(blob: bytes) -> dict[str, float]:
    from capstone import Cs, CS_ARCH_ARM64, CS_MODE_LITTLE_ENDIAN

    code, addr = elf_text(blob)
    machine = struct.unpack_from("<H", blob, 0x12)[0]
    if machine != 183:  # EM_AARCH64
        raise ValueError(f"expected arm64, got e_machine={machine}")

    md = Cs(CS_ARCH_ARM64, CS_MODE_LITTLE_ENDIAN)
    counts: Counter[str] = Counter()
    frames = 0
    total = 0
    for insn in md.disasm(code, addr):
        total += 1
        counts[insn.mnemonic] += 1
        if insn.mnemonic == "sub" and insn.op_str.startswith("sp, sp,"):
            frames += 1

    vec = sum(counts[m] for m in VEC_ARITH)
    return {
        "text_bytes": len(code),
        "insns": total,
        "fmla": counts["fmla"],
        "sdot": counts["sdot"],
        "frames": frames,
        "frames_per_1k": 1000.0 * frames / max(total, 1),
        "vec_per_1k": 1000.0 * vec / max(total, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="APK or .so")
    parser.add_argument("--member", default="libcycloptics.so")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="print the profile without failing (use to inspect a known -O0 build)",
    )
    args = parser.parse_args()

    try:
        from capstone import Cs  # noqa: F401
    except ImportError:
        print("capstone is required: pip install capstone", file=sys.stderr)
        return 5

    try:
        if zipfile.is_zipfile(args.target):
            blob = library_from_apk(args.target, args.member)
        else:
            blob = args.target.read_bytes()
        stats = profile(blob)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"native optimisation check: {exc}", file=sys.stderr)
        return 5

    print(f"native optimisation: {args.target.name} ({args.member})")
    print(
        f"  .text={stats['text_bytes']:,} B  insns={stats['insns']:,}  "
        f"fmla={stats['fmla']:,}  sdot={stats['sdot']:,}"
    )
    print(
        f"  stack frames={stats['frames']:,} ({stats['frames_per_1k']:.2f}/1k insns)"
        f"  vector arith={stats['vec_per_1k']:.2f}/1k insns"
    )

    if args.report_only:
        return 0

    problems = []
    if stats["insns"] < MIN_INSNS:
        problems.append(
            f"only {stats['insns']:,} instructions decoded; expected the full "
            f"llama.cpp/ggml text segment (>= {MIN_INSNS:,})"
        )
    if stats["frames_per_1k"] > MAX_FRAMES_PER_1K:
        problems.append(
            f"{stats['frames_per_1k']:.2f} stack frames per 1k instructions "
            f"(> {MAX_FRAMES_PER_1K}); this is the -O0 signature"
        )
    if stats["vec_per_1k"] < MIN_VEC_PER_1K:
        problems.append(
            f"{stats['vec_per_1k']:.2f} vector arithmetic ops per 1k instructions "
            f"(< {MIN_VEC_PER_1K}); auto-vectorisation looks disabled"
        )

    if problems:
        print("\nFAIL: the native library appears to be built without optimisation.")
        for problem in problems:
            print(f"  - {problem}")
        print(
            "\nAGP maps debuggable variants to CMAKE_BUILD_TYPE=Debug with empty "
            "CMAKE_<LANG>_FLAGS_DEBUG, so clang defaults to -O0. "
            "app/src/main/cpp/CMakeLists.txt appends -O2 via add_compile_options "
            "for CONFIG:Debug; check it still runs before add_subdirectory(). "
            "scripts/report_native_flags.py prints the real command line."
        )
        return 1

    print("  OK: optimised")
    return 0


if __name__ == "__main__":
    sys.exit(main())
