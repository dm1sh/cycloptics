#!/usr/bin/env python3
"""Create the Cycloptics signing key and publish it to GitHub Actions secrets.

The keystore is NEVER committed. It is written to a directory outside the
repository and uploaded, encrypted with libsodium sealed boxes, as:

    CYCLOPTICS_KEYSTORE_BASE64
    CYCLOPTICS_KEYSTORE_PASSWORD
    CYCLOPTICS_KEY_ALIAS
    CYCLOPTICS_KEY_PASSWORD

Both the debug and the release build type sign with this key, so a debug APK can
be installed over a release APK (and vice versa) without uninstalling.

Usage:
    GITHUB_TOKEN=... python3 scripts/setup_signing.py --repo owner/name \
        --out ~/.cycloptics-signing

Requires: keytool (JDK), PyNaCl.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shutil
import string
import subprocess
import sys
import urllib.request
from pathlib import Path

from nacl import encoding, public

API = "https://api.github.com"


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def make_password(n: int = 32) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(n))


def create_keystore(path: Path, alias: str, store_pass: str, key_pass: str) -> None:
    keytool = shutil.which("keytool")
    if keytool is None:
        for candidate in ("/usr/lib/jvm/jdk-17/bin/keytool", "/usr/lib/jvm/jdk-11/bin/keytool"):
            if os.path.exists(candidate):
                keytool = candidate
                break
    if keytool is None:
        sys.exit("keytool not found; install a JDK")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"reusing existing keystore {path}")
        return
    run([
        keytool, "-genkeypair", "-v",
        "-keystore", str(path),
        "-storetype", "PKCS12",
        "-storepass", store_pass,
        "-keypass", key_pass,
        "-alias", alias,
        "-keyalg", "RSA", "-keysize", "4096",
        "-validity", "10950",
        "-dname", "CN=Cycloptics, OU=Mobile, O=Cycloptics, L=Unknown, ST=Unknown, C=DE",
    ])


def gh(token: str, path: str, method: str = "GET", payload: dict | None = None):
    url = f"{API}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req) as r:
        body = r.read()
        return json.loads(body) if body else None


def put_secret(token: str, repo: str, name: str, value: str) -> None:
    key = gh(token, f"/repos/{repo}/actions/secrets/public-key")
    sealed = public.SealedBox(
        public.PublicKey(key["key"].encode(), encoding.Base64Encoder()),
    ).encrypt(value.encode())
    gh(token, f"/repos/{repo}/actions/secrets/{name}", "PUT", {
        "encrypted_value": base64.b64encode(sealed).decode(),
        "key_id": key["key_id"],
    })
    print(f"  secret {name} set")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=str(Path.home() / ".cycloptics-signing"))
    ap.add_argument("--alias", default="cycloptics")
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    store = out / "cycloptics.jks"
    creds_file = out / "credentials.json"

    if creds_file.exists():
        creds = json.loads(creds_file.read_text())
    else:
        # PKCS12 does not support a key password distinct from the store
        # password; keytool silently ignores it, so keep them identical.
        pw = make_password()
        creds = {
            "alias": args.alias,
            "storePassword": pw,
            "keyPassword": pw,
        }
    create_keystore(store, creds["alias"], creds["storePassword"], creds["keyPassword"])
    creds_file.write_text(json.dumps(creds, indent=2))
    os.chmod(creds_file, 0o600)

    b64 = base64.b64encode(store.read_bytes()).decode()
    values = {
        "CYCLOPTICS_KEYSTORE_BASE64": b64,
        "CYCLOPTICS_KEYSTORE_PASSWORD": creds["storePassword"],
        "CYCLOPTICS_KEY_ALIAS": creds["alias"],
        "CYCLOPTICS_KEY_PASSWORD": creds["keyPassword"],
    }

    token = os.environ.get("GITHUB_TOKEN")
    if args.token_file:
        token = Path(args.token_file).expanduser().read_text().strip()
    if args.local_only or not token:
        print("local only; secrets not uploaded")
    else:
        print(f"uploading secrets to {args.repo}")
        for k, v in values.items():
            put_secret(token, args.repo, k, v)

    # A gradle properties file for local builds, kept outside the repo.
    (out / "keystore.properties").write_text(
        f"storeFile={store}\n"
        f"storePassword={creds['storePassword']}\n"
        f"keyAlias={creds['alias']}\n"
        f"keyPassword={creds['keyPassword']}\n"
    )
    print(f"keystore: {store}")
    print(f"sha256:   {subprocess.run(['sha256sum', str(store)], capture_output=True, text=True).stdout.split()[0]}")


if __name__ == "__main__":
    main()
