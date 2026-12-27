# SkyStrike v0.3.1

<!-- impeccable:product-schema 1 -->

## Platform

adaptive

## Users

SkyStrike is a native Windows desktop voice companion for people who want to operate applications by speaking or typing. The workspace keeps common commands, the active model, microphone, voice and safety controls visible. Settings contains advanced controls, workflows and diagnostics.

## First run

- The composer works immediately. The inline checklist supports **Finish setup later** and **Run setup again** in Settings.
- Choose **Instant commands only** or select an exact local or cloud model. Discovery checks configured credentials, Codex and local servers. Only a successful inference verifies a model. Testing sends a fixed prompt without desktop context.
- Choose **Text only**, Parakeet V3 INT8 or Moonshine Base. The download button shows the remaining transfer in decimal MB, including missing ONNX Runtime and Silero VAD files. Approved downloads run in the background with per-stage progress. Whisper requires a loopback server configured with `SKYSTRIKE_WHISPER_ENDPOINT`.
- Test the microphone by saying “Scroll down”. This check displays the transcript and never dispatches a desktop command. Play a Windows voice sample and confirm it sounded right, change voices or mute. The checklist collapses when all three steps are complete.
- Settings persist in `%APPDATA%\PWDS\SkyStrike\settings.json`. Voice assets live under `%LOCALAPPDATA%\PWDS\SkyStrike`. API keys use Windows Credential Manager when available. A vault failure leaves the new key in memory for the session.

## Everyday operation

- **AI brain** shows the provider, exact model, locality and verification status. Select or pin models, test the connection or refresh the catalog. A failed switch shows its error and offers **Switch back** when a verified selection exists. Restoring preferences always resets verification. Retest before planning.
- **Listening** reports the loaded engine and effective accelerator. Use the orb for continuous listening or hold Right Ctrl and release to transcribe. **Speaking** selects Windows voices, previews them and controls mute.
- Instant commands such as “Scroll down”, “New tab” and “Open Notepad” run through the local grammar. Each reply identifies the input, actual command path, model latency when applicable and voice. Incomplete provider streams cannot authorize desktop input.
- **Cloud models receive your prompt and visible window context.** The user must acknowledge this before cloud planning. The request can include recent conversation on the selected model and names of enabled, non-password controls from the target window. Switching models clears that history. Local discovery probes Ollama, LM Studio and vLLM. ChatGPT uses the hardened Codex runner. Azure requires a custom HTTPS endpoint.

## Safety

New installations start in **Dry-Run**. A preview sends no desktop input. Drive requires an explicit mode choice. The header and composer show the current mode and target. The session retains the last non-SkyStrike window, checks its identity and refocuses it before sending input. Open Notepad can launch directly in Drive. Private or background actions require a valid bound target and never fall back to general foreground injection.

Numbers uses live Windows UI Automation controls. Missing or stale targets stop clicks. Sensitive actions such as clicking a numbered Send button require a fresh physical F8 press. Approval covers the displayed action once and expires after 30 seconds. Changes to the target or click patch block execution. Escape cancels the prompt. Physical takeover pauses Drive. Stop, spoken “Stop” and Esc twice cancel the turn, pending approvals and playback.

## Verification

- `skystrike.exe` enables the native overlay by default. Use `--no-overlay` for testing. The `--demo-state ready|switcher|onboarding` fixtures require `--capture`. They run without a live session and provide layout evidence only.
- `skystrike-cli e2e-verify` separates synthesized speech, parsing, safety and protocol checks from live environment probes. Missing files require `--approve-downloads`. Add `--verify-codex` or `--verify-provider ollama --model <id>` for a real inference check. The CLI does not exercise microphone capture, desktop injection or human-audible playback.
- Release checks include formatting, Clippy, locked workspace tests, branding verification and six screenshots. Test the physical Right Ctrl, F8, Esc twice, target drift, real Notepad actions and audible voice-back on a Windows desktop before release.
- For the interactive Windows check, use installed Parakeet files, signed-in Codex, a microphone and speakers. Run `cargo test --locked -p skystrike-ui live_notepad_find_with_voice_back -- --ignored --nocapture`. When prompted, focus a blank English-language Notepad window with Find closed, hold Right Ctrl, say “Find text” and release. The test sends a fixed request to Codex, permits only Ctrl+F in that Notepad window and checks for a new Find field. Listen for the spoken confirmation.
