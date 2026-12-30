<p align="center">
  <a href="https://gerbzz.github.io/SkyStrike/"><strong>SkyStrike website</strong></a>
  &nbsp; · &nbsp; <a href="https://github.com/Gerbzz/SkyStrike/releases/latest">Downloads (Windows, Linux, macOS)</a>
  &nbsp; · &nbsp; <a href="https://github.com/Gerbzz/SkyStrike/actions/workflows/ci-cross-platform.yml">3-OS CI Builds</a>
  &nbsp; · &nbsp; <a href="https://gerbzz.github.io/SkyStrike/#ch-film">Film (0:48)</a>
</p>

<p align="center">
  <a href="https://gerbzz.github.io/SkyStrike/"><img src="docs/assets/skystrike-hero-banner.png" width="100%" alt="SkyStrike — 100% pure-Rust desktop voice & agent companion for Windows, Linux, and macOS" /></a>
</p>

<p align="center">
  <strong>Built the hard way in 100% pure Rust — zero Electron, zero Python, zero runtime bloat. Speak or type a request to point out controls, drive apps and games, run terminals or browser research, or connect via MCP on Windows, Linux, and macOS.</strong>
</p>

<p align="center">
  100% Pure Rust &nbsp; · &nbsp; Windows x64 · Linux x64 · macOS arm64 &nbsp; · &nbsp; <a href="LICENSE">MIT license</a> &nbsp; · &nbsp; <a href="https://github.com/Gerbzz/SkyStrike/actions/workflows/ci-cross-platform.yml">Cross-Platform CI</a> &nbsp; · &nbsp; <a href="CODE_SIGNING_POLICY.md">Code signing</a>
</p>

## Try a command

<p align="center">
  <img src="docs/assets/skystrike-commands.svg" alt="Speak a command, preview the steps, or press Esc twice to stop." width="100%" />
</p>

1. Download the [latest Windows ZIP](https://github.com/Gerbzz/SkyStrike/releases/latest) or grab a CI-verified **Windows x64, Linux x64, or macOS arm64** native binary from [Cross-Platform CI](https://github.com/Gerbzz/SkyStrike/actions/workflows/ci-cross-platform.yml) (each stripped binary is `<= 25 MiB`, zero Electron or Python runtime).
2. Choose **Instant only**, type **Scroll down**, and press **Run** (or press <kbd>Ctrl</kbd>+<kbd>K</kbd> for the command palette). In **Dry-Run**, SkyStrike previews every step without sending input. No model or account is needed.
3. For speech, select **Enable local voice** and approve the on-device voice pack download. Hold <kbd>Right Ctrl</kbd> while you speak, or use **Talk** on the floating bar.
4. Use **Guide** to have SkyStrike point things out, **Drive** to click, type, draw, or run direct terminal/CDP browser & DirectInput game actions, or run `skystrike-cli mcp` / `skystrike-cli connect` to expose SkyStrike as an MCP server to Claude Code, Codex, Cursor, Windsurf, VS Code, Gemini CLI, or Antigravity.

> Press <kbd>Esc</kbd> twice or say **Stop** to cancel a task. Moving your mouse takes back control. Sensitive actions need a physical <kbd>F8</kbd> press. Press <kbd>Esc</kbd> to decline.

## Built the hard way: 100% Pure Rust on Windows, Linux & macOS

- **Cross-platform native HAL**: Windows (`DXGI`, `UI Automation`, `WinRT OCR`, `ConPTY`, `SendInput`/`DirectInput GameMotor`), Linux (`X11`/`Wayland`, `AT-SPI2`, `XTest`/`uinput`), and macOS (`ScreenCaptureKit`, `Accessibility`, `CGEvent`) — all verified green on GitHub Actions (`windows-latest`, `ubuntu-latest`, `macos-latest`).
- **Real developer & desktop tools**: Built-in ConPTY terminal, multi-tab CDP browser pool for live web research, 4-stage 2-pass visual Grounder with 1:1 crop zoom, and dual-protocol inbound + outbound MCP (`stdio`, SSE, Streamable HTTP).
- **Spotify matte neutral dark + PWDS Strike Orange Studio HUD**: `#121212`/`#181818` surfaces, `#F97316` accents, `Ctrl+K` command palette, `Esc×2` hard stop, and physical `F8` confirmation gate.

## See it in action

### “Can you see the sidebar?”

SkyStrike marks the sidebar without taking focus. Watch it highlight the search bar, circle **Deploy Release**, then label 22 controls in response to **Show numbers**.

[![Windows recording of SkyStrike highlighting controls and displaying numbered targets](docs/assets/demo-sidebar-highlight.gif)](https://gerbzz.github.io/SkyStrike/#ch-timeline)

### “Draw a golden cartoon dog in Paint.”

The same request spans a canvas resize, brush strokes, color fills, and a final visual check. This time-lapse condenses the original Windows Paint recording.

[![SkyStrike draws a golden dog with brown ears and a red collar in Windows Paint](docs/assets/demo-paint-dog.gif)](https://gerbzz.github.io/SkyStrike/#ch-film)

[Watch the 48-second launch film with captions and a transcript](https://gerbzz.github.io/SkyStrike/#ch-film)

## Choose where your requests run

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/assets/skystrike-hud-settings.png"><img src="docs/assets/skystrike-hud-settings.png" width="100%" alt="Voice and model settings with Parakeet V3 selected and six cursor styles" /></a>
      <br/><strong>On-device speech</strong><br/>
      Use Parakeet V3 or Moonshine Base for local transcription. Pick a voice, theme, and cursor in Settings.
    </td>
    <td width="50%" valign="top">
      <a href="docs/assets/skystrike-hud-switcher.png"><img src="docs/assets/skystrike-hud-switcher.png" width="100%" alt="Model switcher with favorites, provider accounts, and a connection test" /></a>
      <br/><strong>Local and cloud models</strong><br/>
      Connect Ollama, LM Studio, or vLLM. You can also use a supported cloud account, CLI, or API key.
    </td>
  </tr>
</table>

**Instant only** handles everyday commands locally, including scrolling, opening apps, and changing volume. Try **Scroll down slowly**, then say **Stop**. Drag the floating bar between monitors and double-click its handle to reset its position.

**Cloud sharing** is separate from local speech. An approved cloud destination can receive your prompt and visible window context. Review or revoke access in **Settings → AI & Providers**. [Read the privacy policy](CODE_SIGNING_POLICY.md#4-privacy-policy).

## Development

<details>
<summary><strong>Workspace guide</strong> · Six libraries and two applications</summary>

| Package | What it does |
| --- | --- |
| [skystrike-ui](crates/skystrike-ui) | Renders the Spotify-dark + Strike Orange egui workspace, `Ctrl+K` palette, floating bar, and click-through overlays with tiny-skia. |
| [skystrike-core](crates/skystrike-core) | Runs the 4-stage 2-pass Grounder, task DAG, inbound MCP server, ConPTY terminal, multi-tab CDP browser pool, authority & safety ledgers. |
| [skystrike-win](crates/skystrike-win) | Cross-platform desktop HAL (`DesktopBackend`): Windows DXGI/UIA/WinRT OCR/GameMotor, Linux X11/Wayland/AT-SPI2, and macOS ScreenCaptureKit/CGEvent. |
| [skystrike-voice](crates/skystrike-voice) | Handles audio, Silero VAD, smart-turn endpointing, acoustic barge-in, on-device Parakeet V3 / Moonshine transcription, and KittenTTS. |
| [skystrike-providers](crates/skystrike-providers) | Discovers local & cloud models, runs the outbound MCP broker & loopback model proxy, and manages OS credential storage. |
| [skyproto](crates/skyproto) | Carries frames, CopyRect/ZPaletteRle updates, and UIA trees over shared memory, pipes, and SPKI-pinned QUIC mTLS. |
| [skystrike](apps/skystrike) and [skystrike-cli](apps/skystrike-cli) | Launch the desktop companion or run `mcp`, `connect`, diagnostics, and grounding benchmarks across Windows, Linux, and macOS. |

</details>

<details>
<summary><strong>Build and verify on Windows, Linux, or macOS</strong></summary>

Run these commands from the repository root with Rust stable installed (on Linux install `libx11-dev libxkbcommon-dev libasound2-dev libwayland-dev libdbus-1-dev libatspi2.0-dev pkg-config`):

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --release --bin skystrike --bin skystrike-cli
```

On Windows, you can also verify branding and embedded icons with `py -3 scripts/verify_branding.py --root . --exe target\release\skystrike.exe`.

</details>

### Code signing

Official Windows builds run on GitHub-hosted runners. See the [code signing policy](CODE_SIGNING_POLICY.md) for release checks and instructions to verify your download.

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).
