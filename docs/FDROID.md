# F-Droid inclusion notes

This document is written for the reviewer of the `fdroiddata` merge request, and
for anyone reproducing the build.

## Summary

| Requirement | Status |
| --- | --- |
| Free licence | GPL-3.0-or-later (`LICENSE`) |
| Builds from source with a FLOSS toolchain | Gradle 8.14.3, AGP 8.13.2, Kotlin 2.4.0, NDK r28, CMake 3.22.1 |
| No committed binaries | Enforced by `scripts/verify_foss.py` in CI |
| Native code from source | llama.cpp and DjVuLibre are pinned git submodules |
| Trusted repositories only | `google()`, `mavenCentral()`, `gradlePluginPortal()` |
| No trackers, ads, or GMS | Enforced by the same script, on sources **and** the merged manifest |
| No network access | The `INTERNET` permission is absent from the manifest |
| Fastlane metadata | `metadata/en-US/` |
| Reproducible-build friendly | Wrapper checksum pinned, no build timestamps, procedural icon art |

## Anti-features

We believe none apply, and here is the reasoning rather than just the claim:

* **NonFreeNet / Tracking / Ads** — the app has no `INTERNET` permission. It cannot
  open a socket. There is no analytics SDK, no crash reporter, no remote config.
* **NonFreeAssets** — no model weights, fonts with restricted licences, or other
  non-free assets are bundled. Weights are Apache-2.0 and are supplied by the user
  at runtime through SAF.
* **NonFreeDep** — every dependency is listed below with its licence.
* **UpstreamNonFree** — nothing.

The app does ask the user to obtain model files from Hugging Face. That is a
documented, optional, user-initiated act performed outside the app (browser or
USB transfer); the app itself contains no downloader and no URL fetching code.

## Dependencies

| Component | Version | Licence | How it is built |
| --- | --- | --- | --- |
| llama.cpp | tag `b12621`, commit `e50c254a22c590c9d2a60db86690d48d42497e2b` | MIT | submodule → CMake `externalNativeBuild` |
| DjVuLibre | tag `release.3.5.30`, commit `03e6abd7295c74f795ed70a7118294b25351e0f4` | GPL-2.0-or-later | submodule → CMake, hand-written `config.h`, no external codecs |
| ONNX Runtime | 1.32.0 | MIT | Maven Central AAR (see below) |
| LiteRT-LM | 0.19.1 | Apache-2.0 | Google Maven AAR |
| Gson | 2.14.0 | Apache-2.0 | Maven Central (transitive via LiteRT-LM) |
| AndroidX / Compose | BOM 2026.06.01 | Apache-2.0 | Google Maven |
| Kotlin, coroutines | 2.4.0 / 1.11.0 | Apache-2.0 | Maven Central |
| Markwon (+ tables, tasklist, strikethrough, latex, inline-parser) | 4.6.2 | Apache-2.0 | Maven Central |
| JLaTeXMath-Android | 0.2.0 | GPL-2.0-or-later **with linking exception** | Maven Central (transitive) |
| Gradle wrapper | 8.14.3 | Apache-2.0 | SHA-256 verified against Gradle's published checksum |

`libdjvu` is GPL-2.0-**or-later**, which is why the app is GPL-3.0-or-later rather
than Apache-2.0. JLaTeXMath is GPL-2.0+ **with a linking exception** (verified in
its `LICENSE`), so it does not by itself impose the GPL; DjVuLibre does.

The About screen renders this same list with each licence as a link, and takes
every version from `BuildConfig`, which is generated from the version catalog, so
the screen cannot drift from what was linked in.

## The ONNX Runtime question

PP-DocLayoutV3 and V4 ship official ONNX exports and ONNX Runtime is the only engine
documented to execute that graph. ncnn, MNN and TFLite conversions of V3's mask +
global-pointer ordering heads do not exist in a working form.

Two things a reviewer will want to know:

**1. Is the prebuilt AAR acceptable?**
The inclusion policy allows prebuilt FLOSS binaries from trusted Maven
repositories, and `com.microsoft.onnxruntime:onnxruntime-android` is published on
Maven Central under MIT. It is not vendored in the tree.

We cannot currently offer the usual "build it from a pinned upstream tag"
alternative: **`github.com/microsoft/onnxruntime` has been returning 404 since
around 2026-11-18**, along with its release assets. This was verified directly
(repo API, web URL, codeload tarball and raw.githubusercontent all 404, while
other `microsoft/*` repos resolve). The package registries are unaffected. If
upstream returns, `scripts/build_onnxruntime.sh` describes the from-source route
and we will switch the recipe to it.

**2. What about the telemetry client in that AAR?**
It is real. Inspecting the 1.32.0 AAR shows `ai/onnxruntime/telemetry/HttpClient`,
`HttpClientRequest$Factory$AndroidUrlConnection` and friends. Two independent
mitigations are in place:

* `OrtEnvironment.setTelemetry(false)` is called before the first environment is
  created (`LayoutAnalyzer.create`).
* **The app has no `INTERNET` permission.** Even if telemetry were enabled, the
  process cannot reach the network. This is enforced in CI against the *merged*
  manifest, not just our source manifest, so a transitive dependency cannot add
  it silently.

If the reviewer still prefers no telemetry code in the APK at all, the fallback
is to build ORT from a mirrored source tree with telemetry compiled out; that is
a recipe change, not an app change.

## Building

```bash
git clone --recursive https://github.com/dm1sh/cycloptics.git
cd cycloptics
./gradlew :app:assembleRelease
```

An unsigned release APK is produced when no signing key is configured, which is
what the F-Droid build server wants. CI signs with the project key so that debug
and release APKs are interchangeable for testers.

The recipe in `fdroid/org.cycloptics.app.yml` mirrors this. Notable fields:

* `submodules: true` — required, the native code lives there.
* `ndk: 28.2.13676358` — pinned to match `app/build.gradle.kts`.
* `gradle: [yes]` — only the `:app` module has flavours; no proprietary variants.
* No `rm:` or `scanignore:` entries are needed: nothing binary is committed except
  the official Gradle wrapper, whose checksum fdroidserver already knows.

## Reproducibility notes

* The Gradle distribution SHA-256 is pinned in `gradle-wrapper.properties`.
* `dependenciesInfo` is disabled, so Google's signed dependency-metadata block is
  not embedded.
* Launcher PNGs and store graphics are generated by `scripts/render_icon.py` from
  code, not hand-edited binaries; re-running it reproduces the same bytes.
* Native code is compiled with a fixed NDK revision and `-Wl,--build-id=sha1`.
* llama.cpp's embedded build info derives from the pinned submodule commit, not
  from a wall clock.
