# Signing

Both `debug` and `release` are signed with the same project key, so a tester can
install one over the other without uninstalling first.

## Where the key lives

The keystore is **never committed**. It exists in two places:

1. GitHub Actions repository secrets (used by CI).
2. The maintainer's machine, outside the repository.

| Secret | Contents |
| --- | --- |
| `CYCLOPTICS_KEYSTORE_BASE64` | base64 of the PKCS12 keystore |
| `CYCLOPTICS_KEYSTORE_PASSWORD` | store password |
| `CYCLOPTICS_KEY_ALIAS` | `cycloptics` |
| `CYCLOPTICS_KEY_PASSWORD` | key password (identical to the store password: PKCS12 requires it) |

Key parameters: RSA 4096, **SHA384withRSA** self-signed certificate, 10950 days
(30 years, valid to 2056-11-22), subject
`CN=Cycloptics, OU=Mobile, O=Cycloptics, L=Unknown, ST=Unknown, C=DE`.

Both variants use this one key, so `debug` and `release` are interchangeable on a
tester's device. `versionName` and `versionCode` are independent: the version
string can be reset (it is `1.0.0`) while `versionCode` keeps increasing, which is
what Android and F-Droid actually compare when deciding whether an APK is an
upgrade.

## Regenerating or rotating

```bash
GITHUB_TOKEN=<pat with secrets:write> \
  python3 scripts/setup_signing.py --repo dm1sh/cycloptics --out ~/.cycloptics-signing
```

The script is idempotent: it reuses an existing keystore and credentials file if
present, so re-running it re-uploads the same key rather than creating a new one.
Delete `credentials.json` and `cycloptics.jks` in the output directory first if
you genuinely want to rotate. **Rotating breaks upgrades for existing installs.**

It writes:

```
~/.cycloptics-signing/
├── cycloptics.jks           # the key
├── credentials.json         # passwords
└── keystore.properties      # drop-in for local Gradle builds
```

## Local signed builds

Either export the four environment variables, or copy `keystore.properties` to
the repository root (it is gitignored) and adjust `storeFile` to an absolute path:

```
storeFile=/absolute/path/to/cycloptics.jks
storePassword=...
keyAlias=cycloptics
keyPassword=...
```

`app/build.gradle.kts` reads whichever is present. With neither, `debug` falls
back to the standard Android debug key and `release` is left unsigned — which is
exactly what the F-Droid build server needs, since it signs with its own key.

## Verifying

```bash
$ANDROID_SDK_ROOT/build-tools/36.0.0/apksigner verify --print-certs app-release.apk
```

CI runs this on every artifact and prints the certificate digest, so you can
confirm that a downloaded APK was signed by the project key.
