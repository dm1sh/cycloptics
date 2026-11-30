#!/usr/bin/env bash
# From-source ONNX Runtime for Android — the F-Droid fallback route.
#
# NOT used by the default build. The default build takes the MIT-licensed AAR
# from Maven Central, which the inclusion policy permits for trusted repos, and
# the app has no INTERNET permission so the bundled telemetry client is inert.
#
# This script exists because upstream disappeared: github.com/microsoft/onnxruntime
# has returned 404 since around 2026-11-18. When it comes back (or when a trusted
# mirror is agreed with the F-Droid reviewers), this is the route that removes the
# prebuilt entirely.
#
# Usage:
#   ORT_REPO=https://github.com/microsoft/onnxruntime \
#   ORT_TAG=v1.32.0 \
#   ANDROID_SDK_ROOT=... ANDROID_NDK_HOME=... \
#   scripts/build_onnxruntime.sh
#
# Output: build/ort-android/ containing libonnxruntime.so, libonnxruntime4j_jni.so
# and the ai/onnxruntime Java sources, ready to be consumed by a Gradle source set.

set -euo pipefail

ORT_REPO="${ORT_REPO:-https://github.com/microsoft/onnxruntime}"
ORT_TAG="${ORT_TAG:-v1.32.0}"
ORT_ABI="${ORT_ABI:-arm64-v8a}"
ORT_API="${ORT_API:-26}"
WORK="${WORK:-$PWD/build/ort-src}"
OUT="${OUT:-$PWD/build/ort-android}"

: "${ANDROID_SDK_ROOT:?set ANDROID_SDK_ROOT}"
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"

mkdir -p "$WORK" "$OUT"
if [ ! -d "$WORK/.git" ]; then
  git clone --depth 1 --branch "$ORT_TAG" --recursive "$ORT_REPO" "$WORK"
fi

cd "$WORK"
# Telemetry OFF is the whole point of building from source.
./build.sh \
  --android \
  --android_sdk_path "$ANDROID_SDK_ROOT" \
  --android_ndk_path "$ANDROID_NDK_HOME" \
  --android_api "$ORT_API" \
  --android_abi "$ORT_ABI" \
  --config Release \
  --build_java \
  --parallel \
  --skip_tests \
  --cmake_extra_defines \
      onnxruntime_USE_TELEMETRY=OFF \
      onnxruntime_BUILD_UNIT_TESTS=OFF

BUILD_DIR="$WORK/build/Android/Release"
find "$BUILD_DIR" -name 'libonnxruntime.so' -exec cp -v {} "$OUT/" \;
find "$BUILD_DIR" -name 'libonnxruntime4j_jni.so' -exec cp -v {} "$OUT/" \;
mkdir -p "$OUT/java"
cp -r "$WORK/java/src/main/java/ai" "$OUT/java/"
cp "$WORK/LICENSE" "$OUT/"
cp "$WORK/ThirdPartyNotices.txt" "$OUT/" 2>/dev/null || true

echo
echo "Built to $OUT"
echo "Wire it into Gradle with -Pcycloptics.ort=source once the module is added;"
echo "until then the Maven Central AAR is used. See docs/FDROID.md."
