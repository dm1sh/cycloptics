#!/usr/bin/env python3
#!/usr/bin/env python3
"""Check that androidx dependencies fit the project's compileSdk / AGP.

`checkAarMetadata` fails the build when a dependency demands a newer compileSdk
than the project uses. That failure is cheap to hit and annoying to discover in
CI, so this script reads `minCompileSdk` straight out of the published AARs.

    python3 scripts/check_aar_metadata.py 36 2026.06.01

Exit code is non-zero if any candidate module is too new.
"""
from __future__ import annotations

import io
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

GOOGLE = "https://dl.google.com/dl/android/maven2"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "aar-check"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read()


def pom_versions(bom: str) -> dict[str, str]:
    text = get(f"{GOOGLE}/androidx/compose/compose-bom/{bom}/compose-bom-{bom}.pom").decode()
    out = {}
    for m in re.finditer(
        r"<groupId>([^<]+)</groupId>\s*<artifactId>([^<]+)</artifactId>\s*<version>([^<]+)</version>",
        text,
    ):
        out[f"{m.group(1)}:{m.group(2)}"] = m.group(3)
    return out


def aar_meta(group: str, artifact: str, version: str) -> tuple[str, str, str]:
    path = group.replace(".", "/")
    for name in (f"{artifact}-android", artifact):
        url = f"{GOOGLE}/{path}/{name}/{version}/{name}-{version}.aar"
        try:
            data = get(url)
        except Exception:
            continue
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                meta = z.read("META-INF/com/android/build/gradle/aar-metadata.properties").decode()
        except Exception:
            return (f"{group}:{artifact}:{version}", "?", "no metadata")
        cs = re.search(r"minCompileSdk=(\d+)", meta)
        agp = re.search(r"minAgpVersion=([\d.]+)", meta)
        ext = re.search(r"minCompileSdkExtension=(\d+)", meta)
        return (
            f"{group}:{artifact}:{version}",
            cs.group(1) if cs else "?",
            (agp.group(1) if agp else "?") + (f" (ext {ext.group(1)})" if ext else ""),
        )
    return (f"{group}:{artifact}:{version}", "MISSING", "")


def main() -> int:
    max_sdk = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    boms = sys.argv[2:] or ["2026.06.01"]

    extra = [
        ("androidx.core", "core-ktx", "1.17.0"),
        ("androidx.activity", "activity-compose", "1.12.4"),
        ("androidx.lifecycle", "lifecycle-viewmodel-compose", "2.9.4"),
        ("androidx.lifecycle", "lifecycle-runtime-compose", "2.9.4"),
        ("androidx.documentfile", "documentfile", "1.1.0"),
        ("androidx.exifinterface", "exifinterface", "1.4.1"),
    ]

    failures = 0
    print(f"=== non-Compose AndroidX (limit compileSdk {max_sdk}) ===")
    with ThreadPoolExecutor(8) as ex:
        for coord, cs, agp in ex.map(lambda a: aar_meta(*a), extra):
            too_new = not (cs.isdigit() and int(cs) <= max_sdk)
            if too_new:
                failures += 1
            print(f"  {coord:62s} compileSdk={cs:4s} agp={agp}"
                  f"{'   <-- TOO NEW' if too_new else ''}")

    for bom in boms:
        try:
            versions = pom_versions(bom)
        except Exception as e:
            print(f"\n=== BOM {bom}: {e}")
            continue
        wanted = [
            "androidx.compose.material3:material3",
            "androidx.compose.ui:ui",
            "androidx.compose.animation:animation-core",
            "androidx.compose.foundation:foundation",
            "androidx.compose.material:material-icons-extended",
            "androidx.compose.runtime:runtime",
        ]
        coords = []
        for w in wanted:
            v = versions.get(w)
            if v:
                g, a = w.split(":")
                coords.append((g, a, v))
        print(f"\n=== compose-bom {bom} ===")
        bad = 0
        with ThreadPoolExecutor(8) as ex:
            for coord, cs, agp in ex.map(lambda a: aar_meta(*a), coords):
                too_new = not (cs.isdigit() and int(cs) <= max_sdk)
                if too_new:
                    bad += 1
                print(f"  {coord:62s} compileSdk={cs:4s} agp={agp}"
                      f"{'   <-- TOO NEW' if too_new else ''}")
        print(f"  --> {'USABLE' if bad == 0 else f'{bad} modules too new'}")
        failures += bad
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
