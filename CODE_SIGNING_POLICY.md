# Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).

This policy describes how official Windows release binaries for **SkyStrike** (`Gerbzz/SkyStrike`) are built, verified, and digitally signed. It is maintained in this public repository and reviewed under the same change-control process as source code.

## 1. Scope of Signed Binaries

Official Windows x64 releases published on [GitHub Releases](https://github.com/Gerbzz/SkyStrike/releases) sign only the first-party Rust executables compiled directly from this repository:

- `skystrike.exe` (Windows GUI desktop overlay and voice companion)
- `skystrike-cli.exe` (Windows console diagnostics and benchmark utility)

**Excluded components:** Optional third-party runtimes and ML models downloaded at runtime only after explicit user approval (such as ONNX Runtime, Silero VAD, Parakeet V3, Moonshine Base, or KittenTTS weights) are verified by pinned SHA-256 checksums and are **not** re-signed with SkyStrike's certificate.

## 2. Build Provenance & Security

- **GitHub-Hosted CI Only:** Every signed release artifact is built exclusively on clean, ephemeral GitHub-hosted `windows-latest` runners via [`.github/workflows/release-windows.yml`](.github/workflows/release-windows.yml) from tagged commits on `Gerbzz/SkyStrike`.
- **No Local Signing:** Private signing keys never exist on developer machines, and locally compiled binaries are never submitted for release signing.
- **Automated Verification Gates:** Before signing, the CI workflow enforces branding/icon integrity (`scripts/verify_branding.py`), `cargo fmt --all -- --check`, `cargo clippy --locked --all-targets -- -D warnings`, the full workspace test suite, live Windows UI Automation & confirmation-occlusion tests, PE header checks, CLI smoke tests, and visual HUD captures.
- **Post-Sign Verification & Manifest:** After signing, the workflow verifies every binary with `Get-AuthenticodeSignature` (`Status == Valid` and valid RFC 3161 timestamp) before recording SHA-256 digests in `build-manifest.json` and publishing `SkyStrike-windows-x64.zip`.

## 3. Team Roles & Governance

All personnel holding privileged roles enforce Multi-Factor Authentication (MFA) on both GitHub and SignPath:

- **Committers & Reviewers:** Neil Gerbe (`@Gerbzz`)
- **Release Approvers:** Neil Gerbe (`@Gerbzz`)

External pull requests are reviewed and must pass all GitHub-hosted CI checks before merge. Release signing requests are triggered only from protected release tags (`v*`) or authorized `workflow_dispatch` runs on `main`.

## 4. Privacy Policy

SkyStrike is open-source software licensed under the [MIT License](LICENSE).

- **Zero Telemetry:** SkyStrike binaries contain no analytics, advertising SDKs, or background telemetry.
- **Local-First Audio & Speech:** Microphone capture, VAD, local speech-to-text (Parakeet V3 / Moonshine), and local neural voice synthesis (KittenTTS) run entirely on-device.
- **Explicit Cloud Consent:** Screen frames and prompts are sent to an external AI provider only when the user explicitly selects and approves that cloud model/destination in the UI; consent can be revoked at any time in **Settings → AI & Providers**.
- **No Secret Leakage:** API keys are stored in the Windows Credential Manager and redacted from logs and error messages.

## 5. Independent Verification

Users can verify the publisher signature and SHA-256 integrity of any downloaded release in PowerShell:

```powershell
Get-AuthenticodeSignature .\skystrike.exe | Format-List Status, SignerCertificate, TimeStamperCertificate
Get-AuthenticodeSignature .\skystrike-cli.exe | Format-List Status, SignerCertificate, TimeStamperCertificate
Get-FileHash .\SkyStrike-windows-x64.zip -Algorithm SHA256
```
