# SkyStrike v0.3.1

<!-- impeccable:product-schema 1 -->

## Platform

adaptive

## Users

SkyStrike is a native Windows desktop voice companion for people who want to operate applications by speaking or typing. The workspace keeps common commands, the active model, microphone, voice and safety controls visible. Settings contains advanced controls, workflows and diagnostics.

## First run

- Type a request and press Enter or **Run**. Fresh installations start in **Dry-Run**. **Instant only** can preview commands such as “Scroll down” without an account or a download.
- With no saved choice, SkyStrike prefers a local model (Ollama, LM Studio or vLLM), signed-in ChatGPT Codex, signed-in Claude Code, a configured API provider, then Gemini CLI for chat and previews. Otherwise it starts with instant commands. Discovery preserves saved choices, including an explicit choice of **Instant only**.
- **Enable local voice** is optional. The size reflects missing speech weights, ONNX Runtime and Silero VAD in decimal MB. A fresh Parakeet V3 installation needs about 493 MB. After approval, the button gives way to measured progress, then disappears when the engine loads. You can keep typing throughout.
- Select **Text only** to opt out. **Settings → Voice & Models → Show voice setup** restores the offer without changing your model, voices or download approval. The microphone test and Windows voice previews are optional.
- Settings persist in `%APPDATA%\PWDS\SkyStrike\settings.json`. Voice assets live under `%LOCALAPPDATA%\PWDS\SkyStrike`. API keys use Windows Credential Manager when available. A vault failure leaves a new key in memory for the session.

## Everyday operation

- Click the orb for continuous listening or hold Right Ctrl and release to transcribe. The microphone control reports the loaded engine and accelerator. Choose Parakeet V3, Moonshine Base or a loopback Whisper server configured with `SKYSTRIKE_WHISPER_ENDPOINT`. The speaker control selects and previews Windows voices or mutes replies.
- Open the model control under the input to search across available providers. Star a row to save it in Favorites. Select a row or use a custom model ID to switch immediately. The effort setting appears for supported models. **Add provider** offers CLI sign-in, API keys and loopback server URLs. Azure requires a custom HTTPS endpoint and your deployment ID.
- **Refresh** reads the Codex model cache, the Claude Code catalog and the Gemini CLI bundle on this PC. Each installed CLI list appears as soon as it loads. Server checks run in parallel. Only an approved cloud destination can receive a catalog request. A suggested or discovered model may still be unavailable on your account.
- Favorites and custom IDs belong to the server where you saved them. Replacing the active server returns you to **Instant only** until you choose a model on the new server. Azure keys belong to one HTTPS endpoint and deployment ID. Enter the key explicitly for each new destination.
- A selection starts a background check where permitted. **Test** sends a fixed prompt without desktop context. You can submit a request while a check runs. Only a successful inference that passes the provider’s identity checks yields **Verified** with latency. A successful connection without a serving ID shows **Connected · model unverified** and cannot authorize desktop actions. A failed request offers **Switch back**. Restoring settings clears verification.
- **Cloud models receive your prompt and visible window context.** Selecting a Cloud row with the full destination visible accepts sharing for that destination. When the destination does not fit, review it and choose **Allow** after selection. Automatic selection grants no permission. An uninspected Ollama tag needs separate approval even if the same name previously pointed to a known cloud service. Revoke access in **Settings → AI & Providers**. A request can include recent history on the selected model and enabled, non-password control names. Changing models, credentials or destinations clears the history used for subsequent requests.
- Gemini CLI 0.74.1 supports chat and Dry-Run previews on eligible accounts. Its stream can echo the requested model ID and combine retries without a finish reason. SkyStrike shows **Connected · model unverified** after a successful check and disables live desktop actions for this provider.
- Each turn records the actual command path, input, latency and voice playback state. Instant commands use local grammar. A model can request input only through a complete `<actions>…</actions>` plan.

## Safety

New installations start in **Dry-Run**. A preview sends no desktop input. Drive requires an explicit mode choice. The header shows the mode. The composer names the tracked target. The session retains the last non-SkyStrike window, checks its identity and refocuses it before sending input. Open Notepad can launch directly in Drive. Private or background actions require a valid bound target and never fall back to general foreground injection. Clear the private target in Safety before choosing unrestricted Drive.

Numbers uses live Windows UI Automation controls. Background clicks require a numbered or named control. Use Drive for coordinate gestures. SkyStrike checks the target before each click and reports how many clicks it sent if a gesture stops early. Missing or stale targets and unavailable, changed or masked pixels on drawing surfaces stop the gesture.

Drags require two distinct, identifiable controls. A sensitive action requires a fresh physical F8 press. Check the source and destination before approving a drag. Approval covers the displayed action once and expires after 30 seconds. Escape cancels the prompt. If a drag is interrupted, SkyStrike sends Escape before releasing the mouse button. Physical takeover pauses Drive and leaves the pointer with you. Stop, spoken “Stop” and Esc twice cancel the turn, pending approvals and playback.

## Verification

- `skystrike.exe` enables the native overlay by default. Use `--no-overlay` for testing. The `--demo-state ready|switcher|onboarding` fixtures require `--capture`. They run without a live session and provide layout evidence only.
- `skystrike-cli e2e-verify` separates synthesized speech, parsing, safety and protocol checks from live environment probes. Missing files require `--approve-downloads`. Add `--verify-codex` or `--verify-provider ollama --model <id>` for a real inference check. The CLI does not exercise microphone capture, desktop injection or human-audible playback.
- E2E reports include the build commit from GitHub Actions. For local builds, set `SKYSTRIKE_SOURCE_COMMIT` to the full Git commit and `SKYSTRIKE_TRACKED_CHANGES` to `true` or `false` before building. Missing metadata appears as `null`.
- Release checks include formatting, Clippy, locked workspace tests, branding verification and six screenshots. Test the physical Right Ctrl, F8, Esc twice, target drift, real Notepad actions and audible voice-back on a Windows desktop before release.
- Build the debug GUI and use installed Parakeet V3 files, a microphone, speakers and a blank English-language Notepad window. Close Find before each run. Focus Notepad when prompted, hold physical Right Ctrl, say the exact phrase, then release. Each test permits only Ctrl+F, checks that a new Find field appears in the same Notepad process and window, and asks you to confirm that you heard the reply.
- Run `cargo test --locked -p skystrike-ui live_notepad_local_voice_back -- --ignored --nocapture` and say “find”. The local grammar also recognizes “find text” and “search” in desktop applications.
- For the authenticated check, first select and approve a signed-in Codex model that reports its serving ID and successful turn status. Run `cargo test --locked -p skystrike-ui live_notepad_find_with_voice_back -- --ignored --nocapture` and say “find text in Notepad”. This longer phrase goes to the selected model with an empty list of controls. The test requires an explicit single-action plan.
