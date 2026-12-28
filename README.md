<p align="center">
  <img src="docs/assets/skystrike-hero-banner.png" alt="SkyStrike — Native Rust Voice &amp; Vision Companion for Windows" width="100%" />
</p>

<p align="center">
  <img src="assets/branding/SkyStrike.png" alt="SkyStrike Orbital Badge Logo" width="84" />
</p>

<h1 align="center">SkyStrike</h1>

<p align="center">
  <strong>Native pure-Rust Windows voice &amp; vision companion for operating any desktop app by speech or text.</strong><br/>
  Always-on-top draggable HUD bar · Pokémon-style paged dialogue · Sub-100ms local fast path · Independent visual critic
</p>

<p align="center">
  <a href="https://github.com/Gerbzz/SkyStrike/releases"><img src="https://img.shields.io/badge/Windows%2011-x64%20Native%20Rust-F97316?style=for-the-badge&logo=rust&logoColor=white" alt="Windows 11 Native Rust"/></a>
  <a href="https://github.com/Gerbzz/SkyStrike/actions"><img src="https://img.shields.io/badge/CI-Windows%20Verified-10B981?style=for-the-badge&logo=githubactions&logoColor=white" alt="CI Verified"/></a>
  <a href="CODE_SIGNING_POLICY.md"><img src="https://img.shields.io/badge/Code%20Signing-SignPath%20Foundation-1E293B?style=for-the-badge" alt="SignPath Code Signing"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=for-the-badge" alt="MIT License"/></a>
</p>

---

## Performance & Architecture

<p align="center">
  <img src="docs/assets/skystrike-speed-blobs.svg" alt="SkyStrike Verified Hardware Speed Benchmarks" width="100%" />
</p>

- **Draggable Always-On-Top Floating Bar & Pokémon-Style Dialogue**: Grab the left 6-dot grip handle (`⋮⋮`) to dock the bar anywhere across any monitor (top, bottom, left, or right; double-click the grip to reset). Replies wrap cleanly into multi-page Pokémon-style dialogue with a bouncing Strike Orange `▼` prompt—zero `...` truncation, auto-advancing across pages, and auto-flipping above the bar when docked near the bottom edge.
- **Orbital Badge Companion Cursor**: Six selectable 60 FPS liquid-glass companion silhouettes (**Orbital Badge** default, OG Drop, Badge Pin, Shield Crest, Aero Gem, Comet Core) with embedded state icons, click shockwaves, and `HTTRANSPARENT` click-through hit testing.
- **Instant Local Execution & Express Parallel Lane**: Routine commands (`scroll down`, smooth 30 FPS `scroll down slowly` until `"stop"`, `open Chrome`, tabs, hot UIA `"do you see that search bar?"` highlights) fire in microseconds to milliseconds without waiting on a cloud model—and zero-conflict hardware commands (`volume up/down/set %`, `mute`, `play/pause`, `next/prev`) bypass the queue immediately even while a long creative task is running.
- **Deep Verified Multi-Step Automation**: Complex creative tasks (drawing in Paint, modeling in Blender, multi-step UI workflows) automatically engage full 48-round observe-act-settle iteration with live checklist tracking, 1:1 region zoom, pixel-diff stall detection, multi-monitor awareness, and an independent visual quality critic.
- **Hardwired Safety**: Start in **Guide** or **Dry-Run**, preview any action, and switch to **Drive** when ready. Physical `Esc×2` (`<= 600 ms`) or touching your physical mouse/keyboard immediately halts input; sensitive controls require a physical `F8` hardware key edge; password managers and password fields are masked `#000000` before JPEG encoding.

---

## Interface Showcase

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/skystrike-hud-dark.png" alt="SkyStrike Dark Studio Workspace" width="100%" />
      <p align="center"><strong>Dark Studio Workspace</strong> — Voice orb, live transcript, Drive mode &amp; turn history</p>
    </td>
    <td width="50%">
      <img src="docs/assets/skystrike-hud-settings.png" alt="SkyStrike Settings &amp; Orbital Badge Appearance" width="100%" />
      <p align="center"><strong>Settings &amp; Appearance</strong> — Parakeet V3 / Moonshine STT, KittenTTS voices &amp; 6 cursor styles</p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/skystrike-hud-switcher.png" alt="SkyStrike Model &amp; Provider Switcher" width="100%" />
      <p align="center"><strong>Model &amp; Provider Switcher</strong> — Local Ollama/LM Studio/vLLM, Antigravity, Codex, Claude &amp; APIs</p>
    </td>
    <td width="50%">
      <img src="docs/assets/skystrike-hud-light.png" alt="SkyStrike Light Studio Workspace" width="100%" />
      <p align="center"><strong>Light Studio Theme</strong> — Clean high-contrast desktop companion workspace</p>
    </td>
  </tr>
</table>

---

## Get Started

Type `"Scroll down"` in the composer and press **Run**. To speak, select **Enable local voice** for an approved SHA-256 verified background download (~493 MB for Parakeet V3 INT8 + Silero VAD v4 + ONNX Runtime). Click **TALK** on the floating bar, click the orb, or hold **Right Ctrl** to talk.

Open the model selector to search, star a favorite, or enter an exact model ID. **Instant only** runs local commands completely offline. Use **Add provider** for subscription sign-in (Antigravity CLI, ChatGPT Codex, Claude Code, Gemini CLI), API keys (stored in Windows Credential Manager), or a local loopback server (`Ollama`, `LM Studio`, `vLLM`).

> **Privacy & Cloud Disclosure:** Cloud models receive your prompt and visible window context only after explicit destination approval. Manage or revoke sharing anytime in **Settings → AI & Providers**. Press physical **F8** to confirm sensitive actions, **Escape** to cancel, or **Escape twice** to stop immediately.

---

## Architecture Crates

| Crate / App | Responsibility |
| --- | --- |
| **`crates/skyproto`** | Fixed 24-byte `#[repr(C, packed)]` framing, 4-lane QUIC TLS 1.3 (`quinn`), native Rust WebRTC (`str0m`), WebSocket adapter, zero-copy Windows Shared-Memory SPSC ring buffer & double-buffered UIA arena, `OVERLAPPED` Named Pipe, 64×64 dirty-tile packetizer, and Postcard UIA delta codec. |
| **`crates/skystrike-core`** | Streaming 1-command/line `<actions>` DSL parser (`pixels` & `norm1000`), `<10 µs` precompiled `regex-automata` instant grammar + smooth auto-scroll + hot UIA semantic matcher, `TaskTier` fast/deep router, `SafetyGate` + `patchMatches` drift guard, and `show numbers` badge indexer. |
| **`crates/skystrike-win`** | Per-Monitor DPI v2 aware DXGI Desktop Duplication with speculative speech-start capture & pixel-diff sensor, `#000000` password redaction, WGC `--private APP` capture, Job-Object `--uia-worker` with visible-window clipping & `SetWinEventHook` hot prefetch, frame-safe `SendInput` strokes/clicks with click-through overlay pass-through, and `THREAD_PRIORITY_HIGHEST` LL safety hooks. |
| **`crates/skystrike-voice`** | Offline multi-engine STT (`Parakeet V3 INT8` default, `Moonshine Base`, `Whisper`), hybrid `earshot` + Silero v4 neural VAD (`120 ms` early-STT, `260 ms` act-while-talking pause, `600 ms` smart endpointing), local `KittenTTS-2 Nano` with RAM `StaticClipBank` (`4.5 µs`), WASAPI streams, and `TranscriptEcho` barge-in suppression. |
| **`crates/skystrike-providers`** | Windows Credential Manager key storage, live model discovery, streaming SSE / ACP / CLI adapters (Antigravity CLI, Codex, Claude Code, Gemini CLI, OpenAI, Anthropic, Gemini, Ollama, LM Studio, vLLM, Azure), and guarded MCP connections. |
| **`crates/skystrike-ui`** | Native `eframe`/`egui` workspace, draggable always-on-top layered Win32 overlay (`tiny-skia` + `UpdateLayeredWindowIndirect`), Pokémon-style paged dialogue drawer, 6 liquid-glass companion cursors, and live task queue HUD. |
| **`apps/skystrike` & `apps/skystrike-cli`** | Windows GUI host (`skystrike.exe`) and diagnostics/benchmark CLI (`skystrike-cli.exe` `inspect`, `bench-ipc`, `bench-shootout`, `dry-run`, `verify-uipi`, `proto-selftest`, `e2e-verify`). |

---

## CLI Quick Start

```powershell
skystrike-cli.exe inspect
skystrike-cli.exe proto-selftest
skystrike-cli.exe bench-ipc --iterations 20000
skystrike-cli.exe bench-shootout
skystrike-cli.exe dry-run --line "scroll 0 -360"
skystrike-cli.exe dry-run --natural "scroll down"
skystrike-cli.exe verify-uipi
skystrike-cli.exe e2e-verify --approve-downloads
```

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
