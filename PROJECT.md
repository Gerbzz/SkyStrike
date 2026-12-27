# SkyStrike — PWDS Strike Suite Project Specification

## Product Identity

- **Application:** SkyStrike (`Gerbzz/SkyStrike`)
- **Suite:** PWDS Strike Suite
- **License:** MIT
- **Primary Architecture Targets (Waves 1–3):**
  1. Pure-Rust 4-lane binary transport & Windows SHM/Pipe IPC (`skyproto`)
  2. Zero-LLM `<10 µs` fast paths, safety gate + speculative `prefetch_risk`, and drift verification (`skystrike-core`)
  3. Native Windows 11 DXGI/WGC capture, pre-JPEG PII blackout, Job-Object `--uia-worker` + `SetWinEventHook` prefetch, adaptive `SendInput`, UIPI checks, and LL hardware safety hooks (`skystrike-win`)
  4. WASAPI + adaptive VAD + fast echo suppression + local GPU bridge (`skystrike-voice`)
  5. BYOK 9-route key auto-router, DPAPI Credential Manager vault, hardened `codex exec` transport, legacy app-server protocol tests, streaming Realtime/SSE, and guarded MCP client (`skystrike-providers`)
  6. PWDS 2026 Dark-Studio HUD & per-monitor `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay (`skystrike-ui`)

## Packaging & Release Contract

- `skystrike.exe`: x86_64 Windows GUI subsystem (`2`), statically linked CRT (`+crt-static`), embedded `SkyStrike.ico` (`STRIKE_REQUIRE_ICON=1`) and `SkyStrike-128.rgba` window icon.
- `skystrike-cli.exe`: x86_64 Windows Console subsystem (`3`), statically linked CRT (`+crt-static`).
- CI verifies formatting, Clippy (`-D warnings`), workspace unit tests, branding provenance (`scripts/verify_branding.py`), PE subsystem flags, CLI self-tests, optional Azure Artifact Signing v2, and produces `SkyStrike-windows-x64.zip` + `build-manifest.json`.
