#!/usr/bin/env python3
"""Guard the properties that make Cycloptics acceptable to F-Droid.

Checks, in order:
  1. no prebuilt binaries are committed (except the Gradle wrapper, whose
     SHA-256 is pinned to Gradle's published checksum);
  2. the source manifest requests no INTERNET / CAMERA / storage permission
     (naming one with tools:node="remove" is allowed -- that strips it);
  3. no proprietary repository or tracking dependency sneaks into Gradle;
  4. the native dependencies are submodules, not vendored blobs;
  5. Fastlane metadata exists and is within F-Droid's length limits.

With --apk-manifest PATH it instead inspects a *merged* manifest, which is what
actually ends up in the APK.

Exit code 0 = clean.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Gradle publishes this checksum; matching it proves the jar is the official one.
WRAPPER_SHA256 = "7d3a4ac4de1c32b59bc6a4eb8ecb8e612ccd0cf1ae1e99f66902da64df296172"

BINARY_SUFFIXES = {
    ".so", ".a", ".o", ".jar", ".aar", ".apk", ".aab", ".dex", ".class",
    ".bin", ".gguf", ".onnx", ".pt", ".pth", ".tflite", ".nb",
}
BINARY_ALLOW = {"gradle/wrapper/gradle-wrapper.jar"}

FORBIDDEN_PERMISSIONS = {
    "android.permission.INTERNET",
    "android.permission.ACCESS_NETWORK_STATE",
    "android.permission.ACCESS_WIFI_STATE",
    "android.permission.CAMERA",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.WRITE_EXTERNAL_STORAGE",
    "android.permission.READ_MEDIA_IMAGES",
    "android.permission.MANAGE_EXTERNAL_STORAGE",
}

FORBIDDEN_DEPS = [
    "com.google.firebase", "com.google.android.gms", "crashlytics",
    "com.facebook", "appsflyer", "adjust.sdk", "io.sentry",
    "com.amplitude", "com.mixpanel", "com.segment",
]

ALLOWED_REPOS = ["google()", "mavenCentral()", "gradlePluginPortal()"]


def fail(msg: str, problems: list[str]) -> None:
    problems.append(msg)


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [l for l in out.splitlines() if l]


def check_binaries(files: list[str], problems: list[str]) -> None:
    for f in files:
        p = Path(f)
        if p.suffix.lower() not in BINARY_SUFFIXES:
            continue
        if f in BINARY_ALLOW:
            digest = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
            if digest != WRAPPER_SHA256:
                fail(f"{f}: SHA-256 does not match Gradle's published wrapper checksum", problems)
            continue
        fail(f"{f}: committed binary. Build it from source instead.", problems)


def check_manifest(path: Path, problems: list[str], merged: bool) -> None:
    if not path.exists():
        fail(f"manifest not found: {path}", problems)
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    prefix = "merged " if merged else ""

    # Parse the elements rather than grepping the text: the source manifest
    # legitimately *names* INTERNET and ACCESS_NETWORK_STATE in order to strip
    # them from the merge (tools:node="remove"), and a substring scan cannot
    # tell that apart from requesting them.
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        fail(f"{prefix}manifest is not well-formed XML: {exc}", problems)
        return

    android_ns = "http://schemas.android.com/apk/res/android"
    tools_ns = "http://schemas.android.com/tools"
    for tag in ("uses-permission", "uses-permission-sdk-23"):
        for el in root.iter(tag):
            name = el.get(f"{{{android_ns}}}name", "")
            if name not in FORBIDDEN_PERMISSIONS:
                continue
            node = el.get(f"{{{tools_ns}}}node", "")
            if not merged and node in ("remove", "removeAll"):
                continue  # explicitly stripped from the merge
            fail(f"{prefix}manifest declares {name}", problems)

    if not merged:
        # A removal is only meaningful if the permission is actually merged in
        # by someone; the merged-manifest check in CI is the authoritative one.
        return
    if merged:
        # A dependency could quietly add a network-capable provider or service.
        for marker in ("com.google.firebase", "com.crashlytics", "com.google.android.gms"):
            if marker in text:
                fail(f"merged manifest references {marker}", problems)


def check_gradle(files: list[str], problems: list[str]) -> None:
    for f in files:
        if not (f.endswith(".gradle") or f.endswith(".gradle.kts") or f.endswith("libs.versions.toml")):
            continue
        text = (ROOT / f).read_text(encoding="utf-8")
        for dep in FORBIDDEN_DEPS:
            if dep in text:
                fail(f"{f}: forbidden dependency {dep}", problems)
        for m in re.finditer(r"maven\s*\{\s*url[^}]*\}", text, re.S):
            fail(f"{f}: custom Maven repository is not F-Droid trusted: {m.group(0)[:80]}", problems)


def check_submodules(problems: list[str]) -> None:
    gm = ROOT / ".gitmodules"
    if not gm.exists():
        fail(".gitmodules missing: native deps must be submodules", problems)
        return
    text = gm.read_text()
    for needed in ("third_party/llama.cpp", "third_party/djvulibre"):
        if needed not in text:
            fail(f"{needed} is not declared as a submodule", problems)
    out = subprocess.run(
        ["git", "ls-files", "-s", "third_party"], cwd=ROOT, capture_output=True, text=True,
    ).stdout
    if out.count("160000") < 2:
        fail("native dependencies are not recorded as gitlinks (mode 160000)", problems)


def check_metadata(problems: list[str]) -> None:
    base = ROOT / "metadata/en-US"
    short = base / "short_description.txt"
    full = base / "full_description.txt"
    if not short.exists():
        fail("metadata/en-US/short_description.txt missing", problems)
    elif len(short.read_text().strip()) > 80:
        fail("short_description.txt exceeds 80 characters", problems)
    if not full.exists():
        fail("metadata/en-US/full_description.txt missing", problems)
    elif len(full.read_text()) > 4000:
        fail("full_description.txt exceeds 4000 characters", problems)
    if not (base / "images/icon.png").exists():
        fail("metadata/en-US/images/icon.png missing", problems)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apk-manifest", type=Path, default=None)
    args = ap.parse_args()

    problems: list[str] = []
    if args.apk_manifest:
        check_manifest(args.apk_manifest, problems, merged=True)
    else:
        files = tracked_files()
        check_binaries(files, problems)
        check_manifest(ROOT / "app/src/main/AndroidManifest.xml", problems, merged=False)
        check_gradle(files, problems)
        check_submodules(problems)
        check_metadata(problems)

    if problems:
        print("F-Droid compliance FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("F-Droid compliance: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
