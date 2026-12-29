<p align="center">
  <a href="https://gerbzz.github.io/SkyStrike/"><strong>SkyStrike website</strong></a>
  &nbsp; · &nbsp; <a href="https://github.com/Gerbzz/SkyStrike/releases/latest">Windows download</a>
  &nbsp; · &nbsp; <a href="https://gerbzz.github.io/SkyStrike/#ch-film">Film (0:48)</a>
</p>

<p align="center">
  <a href="https://gerbzz.github.io/SkyStrike/"><img src="docs/assets/skystrike-hero-banner.png" width="100%" alt="SkyStrike — voice control for Windows 11" /></a>
</p>

<p align="center">
  <strong>Speak or type a request. SkyStrike can point to a control, run a shortcut, or work through a task in the app you’re using.</strong>
</p>

<p align="center">
  Native Rust &nbsp; · &nbsp; Windows 11 x64 &nbsp; · &nbsp; <a href="LICENSE">MIT license</a> &nbsp; · &nbsp; <a href="https://github.com/Gerbzz/SkyStrike/actions/workflows/release-windows.yml">Windows builds</a> &nbsp; · &nbsp; <a href="CODE_SIGNING_POLICY.md">Code signing</a>
</p>

## Try a command

<p align="center">
  <img src="docs/assets/skystrike-commands.svg" alt="Speak a command, preview the steps, or press Esc twice to stop." width="100%" />
</p>

1. Download the [latest Windows ZIP](https://github.com/Gerbzz/SkyStrike/releases/latest), extract it, and open `skystrike.exe`.
2. Choose **Instant only**, type **Scroll down**, and press **Run**. In **Dry-Run**, SkyStrike previews the command without sending input. No model or account is needed.
3. For speech, select **Enable local voice** and approve the voice pack download. Hold <kbd>Right Ctrl</kbd> while you speak, or use **Talk** on the floating bar.
4. Use **Guide** to have SkyStrike point things out. Switch to **Drive** when you want it to click, type, or draw. For visual tasks, choose a compatible model in the switcher.

> Press <kbd>Esc</kbd> twice or say **Stop** to cancel a task. Moving your mouse takes back control. Sensitive actions need a physical <kbd>F8</kbd> press. Press <kbd>Esc</kbd> to decline.

## See it on Windows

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
| [skystrike-ui](crates/skystrike-ui) | Renders the egui workspace, floating bar, paged replies, and click-through overlays with tiny-skia. |
| [skystrike-core](crates/skystrike-core) | Parses commands and action plans, matches controls, and handles interruptions and approvals. |
| [skystrike-win](crates/skystrike-win) | Captures Windows displays, masks detected password fields, and manages UI Automation and input. |
| [skystrike-voice](crates/skystrike-voice) | Handles audio, voice activity detection, local transcription, and speech synthesis. |
| [skystrike-providers](crates/skystrike-providers) | Discovers models and connects local servers, cloud APIs, and command-line tools. |
| [skyproto](crates/skyproto) | Carries messages and control updates between processes using shared memory, named pipes, and network transports. |
| [skystrike](apps/skystrike) and [skystrike-cli](apps/skystrike-cli) | Launch the desktop companion or run diagnostics and benchmarks. |

</details>

<details>
<summary><strong>Build and verify on Windows</strong></summary>

Run these commands in PowerShell from the repository root with Rust and Python 3 installed.

```powershell
py -3 scripts/verify_branding.py --root .
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
$env:STRIKE_REQUIRE_ICON = "1"
cargo build --locked --release
py -3 scripts/verify_branding.py --root . --exe target\release\skystrike.exe
```

</details>

### Code signing

Official Windows builds run on GitHub-hosted runners. See the [code signing policy](CODE_SIGNING_POLICY.md) for release checks and instructions to verify your download.

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).
