# SkyStrike v0.3.1

Ultra-low-latency native Windows voice companion and desktop automation cockpit — consent-first local Parakeet V3 speech, native Windows two-way spoken TTS, Active Stack model switcher, Dry-Run default, 4-lane SkyProto transport, hardware-enforced safety, and PWDS 2026 Dark-Studio UX.

## Architecture Crates

- **`crates/skyproto`**: Fixed 24-byte `#[repr(C, packed)]` `SkyProtoFrameHeader` framing, 4-lane multiplexed `quinn` QUIC TLS 1.3 + `rustls/ring` engine, native Rust WebRTC (`str0m` Sans-IO with `48 kHz` Opus + `90 kHz` H.264 + `dcid=0` SCTP DataChannel), binary WebSocket adapter (`tokio-tungstenite`), 120 s HTTP keep-alive pool with `finish_later()`, zero-copy Windows Shared-Memory SPSC ring buffer & double-buffered UIA arena, `OVERLAPPED` Named Pipe (`\\.\pipe\skystrike-ctrl-<pid>`), 64×64 dirty-tile packetizer, and Postcard UIA delta codec.
- **`crates/skystrike-core`**: Streaming 1-command/line DSL `LineParser` (`pixels` & `norm1000`, `<think>` & fence skipping), `<10 µs` precompiled `regex-automata` `instant.match` fast path, `SafetyGate` + concurrent speculative `prefetch_risk` state machine, `patchMatches` 240×108 drift guard (`<= 0.3%`), `+`/`~`/`-` UIA delta diffing, `{{field}}` parameterized workflows, and `show numbers` badge indexer.
- **`crates/skystrike-win`**: DXGI Desktop Duplication pre-copy `GetFrameDirtyRects` 0-ms idle skip, persistent staging texture, scRGB FP16 HDR→SDR LUT, pre-JPEG `#000000` password-manager & `IsPassword + 4px` redaction, verified `WDA_EXCLUDEFROMCAPTURE` readback, WGC `--private APP` capture, Job-Object `--uia-worker` (`1,100 ms` watchdog) + `SetWinEventHook` speculative UIA prefetch, adaptive 32-UTF16 `SendInput` (`15 ms/char` `RichEditD2DPT` fallback) + `ClipCursor` 1×1 borrow + UIPI `TokenIntegrityLevel` + `--private APP` Background UIA/`PostMessageW` delivery, and `THREAD_PRIORITY_HIGHEST` LL hooks (`<= 600 ms` `Esc×2`, `let_go_records`, physical `F8`).
- **`crates/skystrike-voice`**: Handy-powered multi-engine local STT via `transcribe-rs` / ONNX Runtime `load-dynamic` (`Parakeet V3 INT8` default ~20× RT with DirectML GPU / CPU fallback, `Moonshine Base` edge fallback, `Whisper` 100+ language fallback), hybrid `earshot` + Silero v4 neural VAD (`120 ms` early-STT, `260 ms` shortcut pause, `1.0 s` partial intent), verified `%LOCALAPPDATA%\PWDS\SkyStrike\models\` downloader (SHA-256 verified ONNX Runtime, Silero VAD v4, Parakeet V3 INT8, and Moonshine Base; Kokoro ONNX TTS is deferred/unwired), live WASAPI capture/render streams, native Windows two-way spoken TTS voice-back, and `PlaybackMatch` + `TranscriptEcho` barge-in suppression.
- **`crates/skystrike-providers`**: 9+ route BYOK key-prefix auto-router + env-var scrubbing, Windows Credential Manager DPAPI vault (`CredWriteW` / `CredReadW`), hardened ChatGPT `codex exec` ephemeral turn execution (non-interactive, read-only sandbox, isolated config), OpenAI Realtime / Gemini Live / keep-alive SSE client, and guarded MCP JSON-RPC 2.0 stdio client.
- **`crates/skystrike-ui`**: PWDS 2026 Dark-Studio `eframe`/`egui` single-screen Voice Companion HUD (`#111318` / `#181b22` / `#20242e` / `#0c0e13` / `#f97316` + `#38bdf8` telemetry) with Active Stack (AI Brain / Listening / Speaking) switcher, Dry-Run default on fresh install, custom-painted animated Voice Orb, consent-first 1-click offline voice setup (`~493 MB` fresh download including ONNX Runtime + Silero VAD + Parakeet V3 INT8), provider auto-detection + resumable inline AI onboarding, clean `Settings` drawer, Light/System toggle, WCAG AA contrast checks, `Ctrl+Shift+P`/`F1` Command Palette, `--capture OUT.png` exporter, and Win32 virtual-desktop `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay with non-clickable physical-`F8` confirmation indicator.
- **`apps/skystrike` & `apps/skystrike-cli`**: Windows GUI desktop host (`skystrike.exe`, `--uia-worker`, `--private`, `--capture`, `--theme`, `--view`, `--width`, `--height`, `--mode`, `--overlay`) and console diagnostics CLI (`skystrike-cli.exe` `inspect`, `bench-ipc`, `dry-run`, `verify-uipi`, `proto-selftest`, `e2e-verify --approve-downloads`).

## Choosing an AI brain

Open **AI brain** to search across providers, star a model or try a custom model ID. **Instant only** handles local commands without a model. For subscription access, install the official Codex, Claude Code or Gemini CLI and use its sign-in button. API keys are a separate option. A candidate replaces the current model only after a successful inference check.

SkyStrike asks before sharing prompts, history and visible control names with a cloud or unclassified destination. You can revoke sharing under **Settings → AI brain and keys**. Dry-Run previews desktop input, but a model request can still use a destination you approved. Only complete plans enclosed in `<actions>…</actions>` can request desktop input. Use physical F8 to approve a pending action or press Escape to cancel.

## CLI Quick Start

```powershell
skystrike-cli.exe inspect
skystrike-cli.exe proto-selftest
skystrike-cli.exe bench-ipc --iterations 20000
skystrike-cli.exe dry-run --line "scroll 0 -360"
skystrike-cli.exe dry-run --natural "scroll down"
skystrike-cli.exe verify-uipi
skystrike-cli.exe e2e-verify --approve-downloads
```

`e2e-verify` synthesizes speech and checks transcription, command matching and reply synthesis. A successful `synthesized_ok` result leaves `live_verified` false. Physical microphone input, control of Notepad and audible playback require the separate operator tests.

## Build & Verification (Windows)

```powershell
python scripts/verify_branding.py --root .
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
$env:STRIKE_REQUIRE_ICON = "1"
cargo build --locked --release
python scripts/verify_branding.py --root . --exe target\release\skystrike.exe
```

## License & Attribution

Licensed under the MIT License ([LICENSE](LICENSE)). See [ATTRIBUTION.md](ATTRIBUTION.md) for upstream inspirations and research credits.
