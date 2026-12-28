# SkyStrike

SkyStrike is a native Windows voice companion for operating desktop apps by speech or text. Start in Dry-Run, preview a command, and switch to Drive when you want SkyStrike to act.

## Get started

Type “Scroll down” in the composer and press **Run**. To speak, select **Enable local voice** for an approved background download (about 493 MB for a fresh Parakeet V3 installation). Click the orb or hold Right Ctrl to talk. The microphone and speaker controls change the input device, speech engine, Windows voice and mute state.

Open the model control below the input to search, star a favorite or enter an exact model ID. **Instant only** runs local commands without a model. Use **Add provider** for subscription sign-in, API keys or a loopback server URL. **Refresh** rereads local CLI catalogs and queries available servers. The picker includes suggested models alongside discovered IDs. Account access is checked separately.

On first launch, SkyStrike looks for a local model (Ollama, LM Studio or vLLM), signed-in ChatGPT Codex, signed-in Claude Code, a configured API provider and finally Gemini CLI for chat and previews. If none is available, it starts with **Instant only**. Your saved selection takes precedence on later launches.

Codex models come from `%USERPROFILE%\.codex\models_cache.json`. Review utilities appear only in search. Claude Code reads `%USERPROFILE%\.claude\cache\model-catalog`. Gemini CLI combines its installed bundle with suggestions including Neon, Carbon, Hydrogen and Helium. You can enter a custom ID before an updated catalog reaches your PC.

Selecting a model makes it active immediately. **Test** checks inference without desktop context. **Verified** appears only after a successful response. If a request fails, use **Switch back**.

**Cloud models receive your prompt and visible window context.** Selecting a Cloud model approves sharing only when the picker shows the full destination. If the URL doesn’t fit, close the picker, review the full address in the wrapped prompt and select **Allow** to share. Automatic selection and unknown locations also require separate approval. Revoke sharing in **Settings → AI & Providers**. Dry-Run previews desktop actions while still allowing approved model requests. Only complete `<actions>…</actions>` plans can request model-driven input. Press physical F8 to approve a pending action, Escape to cancel or Escape twice to stop.

## Architecture Crates

- **`crates/skyproto`**: Fixed 24-byte `#[repr(C, packed)]` `SkyProtoFrameHeader` framing, 4-lane multiplexed `quinn` QUIC TLS 1.3 + `rustls/ring` engine, native Rust WebRTC (`str0m` Sans-IO with `48 kHz` Opus + `90 kHz` H.264 + `dcid=0` SCTP DataChannel), binary WebSocket adapter (`tokio-tungstenite`), 120 s HTTP keep-alive pool with `finish_later()`, zero-copy Windows Shared-Memory SPSC ring buffer & double-buffered UIA arena, `OVERLAPPED` Named Pipe (`\\.\pipe\skystrike-ctrl-<pid>`), 64×64 dirty-tile packetizer, and Postcard UIA delta codec.
- **`crates/skystrike-core`**: Streaming 1-command/line DSL `LineParser` (`pixels` & `norm1000`, `<think>` & fence skipping), `<10 µs` precompiled `regex-automata` `instant.match` fast path, `SafetyGate` + concurrent speculative `prefetch_risk` state machine, `patchMatches` 240×108 drift guard (`<= 0.3%`), `+`/`~`/`-` UIA delta diffing, `{{field}}` parameterized workflows, and `show numbers` badge indexer.
- **`crates/skystrike-win`**: DXGI Desktop Duplication pre-copy `GetFrameDirtyRects` 0-ms idle skip, persistent staging texture, scRGB FP16 HDR→SDR LUT, pre-JPEG `#000000` password-manager & `IsPassword + 4px` redaction, verified `WDA_EXCLUDEFROMCAPTURE` readback, WGC `--private APP` capture, Job-Object `--uia-worker` (`1,100 ms` watchdog) + `SetWinEventHook` speculative UIA prefetch, adaptive 32-UTF16 `SendInput` (`15 ms/char` `RichEditD2DPT` fallback) + `ClipCursor` 1×1 borrow + UIPI `TokenIntegrityLevel` + `--private APP` Background UIA/`PostMessageW` delivery, and `THREAD_PRIORITY_HIGHEST` LL hooks (`<= 600 ms` `Esc×2`, `let_go_records`, physical `F8`).
- **`crates/skystrike-voice`**: Handy-powered multi-engine local STT via `transcribe-rs` / ONNX Runtime `load-dynamic` (`Parakeet V3 INT8` default ~20× RT with DirectML GPU / CPU fallback, `Moonshine Base` edge fallback, `Whisper` 100+ language fallback), hybrid `earshot` + Silero v4 neural VAD (`120 ms` early-STT, `260 ms` shortcut pause, `1.0 s` partial intent), verified `%LOCALAPPDATA%\PWDS\SkyStrike\models\` downloader (SHA-256 verified ONNX Runtime, Silero VAD v4, Parakeet V3 INT8, and Moonshine Base; Kokoro ONNX TTS is deferred/unwired), live WASAPI capture/render streams, native Windows two-way spoken TTS voice-back, and `PlaybackMatch` + `TranscriptEcho` barge-in suppression.
- **`crates/skystrike-providers`** handles API keys, Windows Credential Manager, model discovery, streaming requests and guarded MCP connections. ChatGPT Codex, Claude Code and Gemini CLI run text-only turns with prompts on standard input.
- **`crates/skystrike-ui`** provides a native `eframe`/`egui` workspace with a voice orb, conversation feed, unified composer, Settings, a command palette (F1 or Ctrl+Shift+P) and a Win32 click-through overlay. The physical F8 indicator is informational.
- **`apps/skystrike` & `apps/skystrike-cli`**: Windows GUI desktop host (`skystrike.exe`, `--uia-worker`, `--private`, `--capture`, `--theme`, `--view`, `--width`, `--height`, `--mode`, `--overlay`) and console diagnostics CLI (`skystrike-cli.exe` `inspect`, `bench-ipc`, `dry-run`, `verify-uipi`, `proto-selftest`, `e2e-verify --approve-downloads`).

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
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo check --locked --workspace --all-targets
cargo test --locked --workspace
$env:STRIKE_REQUIRE_ICON = "1"
cargo build --locked --release
python scripts/verify_branding.py --root . --exe target\release\skystrike.exe
```

## Code Signing & Security

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).

Official Windows release binaries are built exclusively on GitHub-hosted runners and governed by our public [Code Signing Policy](CODE_SIGNING_POLICY.md).

## License & Attribution

Licensed under the MIT License ([LICENSE](LICENSE)). See [ATTRIBUTION.md](ATTRIBUTION.md) for upstream inspirations and research credits.
