# Product

<!-- impeccable:product-schema 1 -->

## Platform

adaptive

## Users

- **Primary user:** Windows desktop users who want hands-free voice control and natural-language desktop automation without managing model downloads, endpoints, or developer menus.
- **Secondary user:** Power users and developers within the PWDS Strike Suite who inspect safety decisions, configure BYOK or local LLM routes, author parameterized `{{field}}` workflows, or target background windows (`--private APP`).

## Product Purpose

SkyStrike is a native Windows desktop voice companion and low-latency automation agent for the PWDS Strike Suite. On first launch it feels effortless: click the center Voice Orb (or hold `Right Ctrl`), speak or type a command, hear concise two-way spoken confirmation, and watch verified UI actions execute safely.

## Positioning

- **Consent-first local voice:** On first launch when voice models aren't yet installed, displays a transparent 1-click consent card (`~680 MB` total: NVIDIA Parakeet V3 INT8, Silero VAD v4, and Microsoft ONNX Runtime) stored into `%LOCALAPPDATA%\PWDS\SkyStrike\` with live progress and instant in-process hot-loading once approved.
- **Sub-10 microsecond deterministic fast path:** Common desktop intents (`scroll`, `tab`, `zoom`, `undo`/`redo`, `click #N`, `open ...`, `press ...`) resolve locally in `< 10 µs` via precompiled `regex-automata` with zero LLM latency or cloud cost.
- **Hardware-enforced Windows safety:** Dedicated `THREAD_PRIORITY_HIGHEST` low-level hooks provide `<= 400 ms` `Esc×2` emergency kill, `450 ms` physical takeover yield, `F8` hardware confirmation for critical actions, `patchMatches` visual drift guard (`<= 0.3%`), pre-JPEG `#000000` password-manager redaction, and verified `WDA_EXCLUDEFROMCAPTURE` click-through overlays.

## Operating Context

- **Primary mode:** Operate — single-screen Voice Companion window (`1280×800` default) built in pure Rust (`eframe`/`egui` + Win32 `tiny-skia` `UpdateLayeredWindowIndirect` layered overlay).
- **Companion surfaces:**
  - `skystrike.exe` — GUI Voice Companion, background `--uia-worker`, `--private APP` background UIA/`PostMessageW` targeter, and `--capture` proof renderer.
  - `skystrike-cli.exe` — Console diagnostics (`inspect`, `bench-ipc`, `dry-run`, `verify-uipi`, `proto-selftest`, `e2e-verify --approve-downloads`).

## Capabilities and Constraints

- **Voice pipeline:** WASAPI 16 kHz capture -> `PlaybackMatch` / `TranscriptEcho` echo & barge-in cancellation -> `earshot` + Silero v4 hybrid neural VAD -> Parakeet V3 INT8 / Moonshine Base / Whisper STT -> Windows WinRT two-way spoken TTS.
- **AI planning & BYOK routing:** Auto-detects Windows Credential Manager (DPAPI) secrets, environment keys, local Ollama (`127.0.0.1:11434`), LM Studio (`127.0.0.1:1234`), vLLM (`127.0.0.1:8000`), and hardened `codex app-server` (`ChatGPT`). Supports 12 routes with key-prefix detection (`sk-or-`, `AIza`, `vck_`, `sk-tr-v1-`, `sk-ant-`, `sk-`).
- **Transport & IPC:** Pure-Rust `skyproto` 24-byte packed headers, 4-lane multiplexed `quinn` QUIC TLS 1.3, Sans-IO `str0m` WebRTC (`48 kHz` Opus + `90 kHz` H.264 + `dcid=0` SCTP), Windows SHM ring/arena, and `OVERLAPPED` Named Pipes.
- **Security invariants:** Provider API keys are scrubbed from child process environments (`MCP`, `codex app-server`, launched apps); HTTPS-only `open_url` validation blocks `javascript:`, `file://`, and local hosts.

## Brand Commitments

- **Suite:** PWDS Strike Suite (`Gerbzz/SkyStrike`, MIT License).
- **Identity:** Embedded `SkyStrike.ico` (7-size ICO), `SkyStrike-128.rgba` window icon, `PWDS-logo.png`, and Strike Orange (`#f97316`) + Dark-Studio (`#111318`) palette verified by `scripts/verify_branding.py`.
- **Plain-language copy:** Active-voice user labels, friendly inline onboarding when an AI key is needed, and zero raw struct dumps or internal error jargon on the primary stage.

## Evidence on Hand

- `PROJECT.md` and `README.md` — architecture targets, crate boundaries, and CLI verification commands.
- `assets/branding/provenance.json` — SHA-256 verified brand icons and vector assets.
- `crates/skystrike-ui/src/theme.rs` — WCAG AA contrast test suite across Dark and Light themes.

## Product Principles

1. **One screen to start talking:** Launch straight into the Voice Companion with an unmistakable primary Voice Orb and command composer; tuck engineering panels behind a quiet `Settings` trigger.
2. **Consent-first, fail-graceful local voice:** Never silently download large model weights on startup without explicit user approval; once approved (`%APPDATA%\PWDS\SkyStrike\settings.json`), provision cleanly in the background with live progress and clear recovery.
3. **Local fast paths first:** Execute deterministic commands in microseconds with calm spoken confirmation before ever reaching out to an external LLM.
4. **Safety is physical and visible:** `Esc×2`, `Dry-Run`, `Show Numbers`, and overlay reticles keep the human unequivocally in control of every desktop side effect.

## Accessibility & Inclusion

- Both Dark and Light themes enforce WCAG AA (`>= 4.5:1` text contrast, `>= 3.0:1` UI element contrast) verified by automated unit tests.
- Every voice action has a full keyboard/text equivalent via the bottom command composer, `Right Ctrl` push-to-talk, `Esc×2` emergency stop, and `Ctrl+Shift+P` / `F1` Command Palette.
- Spoken two-way TTS replies include a single-click `Speak Back` mute toggle and voice selector.
