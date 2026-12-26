# SkyStrike

Ultra-low-latency native Windows desktop perception, voice, safety, and automation studio — built in pure Rust for the **PWDS Strike Suite**.

## Architecture Crates

- **`crates/skyproto`**: Fixed 24-byte `#[repr(C, packed)]` `SkyProtoFrameHeader` framing, 4-lane multiplexed `quinn` QUIC TLS 1.3 + `rustls/ring` engine, binary WebSocket adapter (`tokio-tungstenite`), 120 s HTTP keep-alive pool with `finish_later()`, zero-copy Windows Shared-Memory SPSC ring buffer & double-buffered UIA arena, `OVERLAPPED` Named Pipe (`\\.\pipe\skystrike-ctrl-<pid>`), 64×64 dirty-tile packetizer, and Postcard UIA delta codec.
- **`crates/skystrike-core`**: Streaming 1-command/line DSL `LineParser` (`pixels` & `norm1000`, `<think>` & fence skipping), `<10 µs` precompiled `regex-automata` `instant.match` fast path, `SafetyGate` + concurrent speculative `prefetch_risk` state machine, `patchMatches` 240×108 drift guard (`<= 0.3%`), `+`/`~`/`-` UIA delta diffing, `{{field}}` parameterized workflows, and `show numbers` badge indexer.
- **`crates/skystrike-win`**: DXGI Desktop Duplication pre-copy `GetFrameDirtyRects` 0-ms idle skip, persistent staging texture, scRGB FP16 HDR→SDR LUT, pre-JPEG `#000000` password-manager & `IsPassword + 4px` redaction, verified `WDA_EXCLUDEFROMCAPTURE` readback, WGC `--private APP` capture, Job-Object `--uia-worker` (`1,100 ms` watchdog) + `SetWinEventHook` speculative UIA prefetch, adaptive 32-UTF16 `SendInput` (`15 ms/char` `RichEditD2DPT` fallback) + `ClipCursor` 1×1 borrow + UIPI `TokenIntegrityLevel`, and `THREAD_PRIORITY_HIGHEST` LL hooks (`<= 400 ms` `Esc×2`, `let_go_records`, physical `F8`).
- **`crates/skystrike-voice`**: WASAPI endpoint & mix-format integration, adaptive energy VAD (`120 ms` early-STT, `260 ms` shortcut pause, `1.0 s` partial intent), 20 ms Opus/PCM16 packetizer, `PlaybackMatch` + `TranscriptEcho` barge-in suppression, and local RTX DXGI GPU / Whisper / Ollama / LM Studio / vLLM bridges.
- **`crates/skystrike-providers`**: 9+ route BYOK key-prefix auto-router + env-var scrubbing, Windows Credential Manager DPAPI vault (`CredWriteW` / `CredReadW`), hardened ChatGPT `codex app-server` launcher, OpenAI Realtime / Gemini Live / keep-alive SSE client, and guarded MCP JSON-RPC 2.0 stdio client.
- **`crates/skystrike-ui`**: PWDS 2026 Dark-Studio `eframe`/`egui` HUD (`#111318` / `#181b22` / `#20242e` / `#0c0e13` / `#f97316`), Light/System toggle, WCAG AA contrast checks, `Ctrl+Shift+P`/`F1` Command Palette, `--capture OUT.png` exporter, and Win32 per-monitor `tiny-skia` `UpdateLayeredWindowIndirect` click-through overlay.
- **`apps/skystrike` & `apps/skystrike-cli`**: Windows GUI desktop host (`skystrike.exe`, `--uia-worker`, `--private`, `--capture`, `--mode`, `--overlay`) and console diagnostics CLI (`skystrike-cli.exe` `inspect`, `bench-ipc`, `dry-run`, `verify-uipi`, `proto-selftest`).

## CLI Quick Start

```powershell
skystrike-cli.exe inspect
skystrike-cli.exe proto-selftest
skystrike-cli.exe bench-ipc --iterations 20000
skystrike-cli.exe dry-run --line "scroll down"
skystrike-cli.exe verify-uipi
```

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
