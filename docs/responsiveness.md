# Browser discovery, local vision and response timing

## Using the app

* Try “pull up Discord”, “fire up calculator” or “go back one tab”. Browser navigation shortcuts require a recognized browser. Instant commands still run through the session's existing mode and permission checks.
* In Drive with an ordinary browser focused, try “scroll up until you see export”, “scroll down to comments” or “look through this page for shipping”. This search only looks for words in visible accessibility labels. It keeps the same window and title, checks for takeover and protected targets, runs at most eight scrolls, checks unchanged views again and can reverse direction. It never clicks a search result by itself. Dynamic content, browser chrome and missing accessibility data can limit results.
* In Drive, “point at the blue circle” uses a local binary shape classifier with GPU scoring when available. The detector handles a limited palette and a few shapes. Visual clicks require a unique enabled, identifiable UI control centered on the match and ordinary target validation. Otherwise a match is marked without clicking. This is not a language model or unrestricted automatic pointing.
* Use the existing Stop or physical interrupt for cancellation. Guide, Dry-Run, private sessions and preview-only routes keep their restrictions.

## Checking what happened after a click

For a model-driven task, a quiet ordinary button with the same identity and a valid fresh observation can now get one extra look per turn. Eligible single left clicks on a canvas without a unique accessible control can also request a fresh view. This step uses the selected, verified model, the same sharing consent and the normal spend limits. It can incur one additional model round. Local-only clicks never start a model request through this path. A missing target image, revoked permission, changed window, interruption, stale evidence or unavailable model can still stop the task.

The pending steps and queued requests are discarded. Only the original goal survives. When another look is possible, quiet page polling hands off after about 250 ms instead of waiting out the normal 950 ms. The model must inspect a new full frame of the same window. It may ask a question, suggest a different single control or, for an identified button, propose a small vertical scroll. A new activation in this uncertain state requires physical confirmation with F8. SkyStrike rejects repeat clicks, shortcuts, multi-action replies and unsupported completion claims. A changed screen alone cannot prove the user's goal was met.

The HUD recognizes a return to the exact original target even if it happened before the handoff. After one activation request Windows has up to 80 ms to settle. An unrelated foreground window, a layout change or a lost control grant stops the handoff. The run inspector records the reason without including the title or request.

The offline regression suites can be run with `cargo test --locked -p skystrike-ui --lib -- click_review` and `cargo test --locked -p skystrike-ui --features portable-backend --lib -- click_review`. They simulate model output and Windows observations. They do not exercise a hosted model or a person's foreground app.

Open **Diagnostics → Run inspector**, choose the turn and look for the proposed actions, dispatch and verification messages. The outline shows the first eight action types in each batch and the count of any others. “Discarded after click” lists commands that will not run, including any premature completion report. “None” means the batch had no more commands. The model might have intended to inspect another frame before proposing more. These outline events live in the session and omit parameters, typed text, URLs and prompts. The on-disk action history cannot reconstruct a model's unused steps.

A single Drive click can produce several kinds of evidence. SkyStrike checks the original window, process lifetime, layout and target. A change to a checkbox, expansion or selection, verified keyboard focus on the same editor, or a reaction of a button or its page can justify looking again. The old command tail is discarded and the original goal is checked against a fresh view. Each accessibility request has a 650 ms deadline. A quiet page can be sampled at 100 ms intervals for roughly a second. None of these signals by itself establishes goal completion.

Before a browser click, the app can recenter a small miss on a unique named control if there is no competing target at the proposed point. It also checks the actual cursor before pressing. After dispatch, a quiet screen alone never causes a second click. A switched window receives no follow-up input. Where recovery is permitted the original window has four seconds to return, then SkyStrike refreshes its view. A changed layout can trigger one fresh plan. Uncertainty, an expired grant, protected content and physical takeover can end the task. The app does not minimize other windows.

An editor with an unavailable offscreen property must still be the approved, enabled, non-password Edit or Document. The runtime identity and keyboard focus must agree with the exact control under a hit test at its center in the foreground window. An explicit offscreen result remains blocked. A visible empty editor can be tracked before it gains focus.

## Voice, evidence and sketching

* The HUD keeps the last completed transcript. Stop can still interrupt an active task. Dictation, launches, questions and compound utterances wait for the final speech segment instead of committing an early partial. The unquoted, short voice shortcut `type in …` strips one recognizer-added terminal period for simple words. Quoted content and typed punctuation remain literal. Speech recognition can still mishear audio.
* A verified app transition retires steps for the old window. An application launch may take up to 12 seconds. Visible browser requests use the normal desktop where possible. The app can ask the planner once to move work out of an isolated tab. Ambiguity can require clarification.
* Daily `stages-*.jsonl` entries contain a timestamp, turn and stage. They indicate capture, sketch planning, provider failure and rejected input without storing spoken words, screenshots, paths or labels. A captured frame alone does not prove provider receipt.
* For repeated shapes, `mirror` after a fitted path reflects it about its local horizontal midpoint. In simple freehand work, a later stroke that overlaps an earlier foreground contour can be shortened to its single visible arc. Nested detail and ambiguous split arcs are preserved. Deliberate overlaps, diagrams and some other styles are excluded. This heuristic depends on the planner placing foreground paths first and cannot judge artistic quality. Normal input gates and independent result review remain in effect.
* For a rotationally symmetric 3D object, the planner can supply `browser revolve "mm" "0 12 2 14 60 9 65 10"` via the shared file handoff. The numbers are height and radius in millimeters. The tool accepts 3 to 48 pairs, first height zero, then increasing heights up to 4,000 mm with positive radii of 0.1 to 1,000 mm. It creates a closed, smoothed OBJ in meters in Downloads after explicit review, with a content-derived name and no overwrite. The app never runs model-supplied code. Import and appearance in a 3D application require a separate observation.

## How models can use the tools

The common planner accepts both the text DSL and validated native browser calls. Native calls take an operation, a target and an optional second value. Native browser operations are standalone. A new action never acquires input authority from a partial model response. The service still needs to return a complete response with acceptable model identification. Some providers only support preview.

| Operation | Effect |
| --- | --- |
| `open_url "https://…"` or native `browser show` | Open a public URL in the visible default browser and check the resulting window. |
| `browser seek "keywords"` | Search the current foreground browser. Return evidence for the next planning round. |
| `browser open "https://…"` | Start a fresh isolated Chromium session. Check for a rendered page before planning the next action. |
| `browser scan "keywords"` | Rank rendered headings, controls and excerpts, including those outside the viewport. Same-origin, top frame only. |
| `browser scroll_to "exact text"` and `browser click "exact name"` | Use named controls in the isolated session. A fresh page observation can accompany the receipt. |
| `browser download "URL" "SHA256"` | Request a separate reviewed public HTTPS transfer to a new digest-named folder under Downloads. An externally known expected digest is required. |
| `browser deliver "source" "folder/new-file"` | Request a reviewed copy from Downloads into an existing Documents subfolder. |

The file path is relative to the standard local user profile on Windows. Use forward slashes, plain ASCII names and a new destination. The app supports small ordinary data files up to 4 MiB. The allowlist covers text, Markdown, JSON, JSON build data, PNG and JPEG. A successful receipt means the reviewed bytes reached the destination. It says nothing about application compatibility. Never treat a model-supplied checksum as independent evidence of authorship. Confirm the actual source and destination. Each transfer needs fresh physical approval, including with Turbo. Source changes, symlinks, collisions and failed authorization prevent publication. The staged file and approved new document are never executed.

The page reader runs inside a separate Chromium world. It omits form fields and hidden content, limits text and filters sensitive matches. Treat all page content as untrusted. Results inform the next authorized planner request. Do not use cloud sharing for confidential pages. The isolated browser has no personal cookies and cannot take over an existing signed-in tab.

## Reproducing measurements on Windows

Build once and time the resulting release executable separately.

```powershell
cargo build --locked --release -p skystrike-ui -p skystrike -p skystrike-cli --bins --example skystrike_aim
.\target\release\examples\skystrike_aim.exe
.\target\release\examples\skystrike_aim.exe --loopback
```

The first run scores synthetic targets locally. The second sends the same synthetic JPEGs over a single local HTTP connection to a pixel-based fixture that emits native click calls. It exercises the production request encoder, model checks, decoder and browser receiver. Neither command contacts a cloud model. The optional explicit OpenAI benchmark mode requires its own benchmark key and may incur costs. Keep it off for offline validation.

The receiver accepts trusted pointer events on a private canvas and counts misses. A deliberate miss and warm-up occur before timing. The clock runs from start to the thirtieth accepted press, including redraws between hits. The fixed scene contains one round target at a time. The page never supplies its coordinates to the recognizer. The browser uses a temporary profile with no external navigation. Another fixture starts below an export control, reads the ranked page, downloads generated data and verifies the destination bytes using a test approval. There is no application or account integration in the fixture.

These timings exclude speech, real model inference, the OS input path, human approvals and internet latency. Compare cloud agents only with equivalent targets, input and receipt rules, model, server locality and network conditions. A specialist detector score does not establish broad task success. For context see [FlashCUA's measurements](https://cmu-l3.github.io/blog/2026/flashcua/).

Windows uses DirectX 12, Linux uses Vulkan and macOS uses Metal for wgpu by default. The separate Glow renderer remains available. The optional `skystrike-ui/full-renderers` feature restores wgpu's broader backend selection.

## Fast paths and measurement

* A direct app launch or focus followed by one explicit short dictation or ordinary wheel step can stay local. The app transition must be verified first. Typing requires a fresh, uniquely focused, enabled, non-password editor. Existing approval, drift, interruption and protected-window checks still apply. A drawing, send request or longer instruction stays with the planner.
* The first routine visual request for a named control can prioritize likely candidates from the entire accessibility snapshot, using at most 24 entries when the matches fit. The original identifiers remain valid. A missing match, many candidates or a more involved request keeps the broader list.
* A bound click starts a local accessibility read alongside the visual stability check. If fresh evidence arrives, the pixel wait may end early. The post-action reviewer still needs a fresh observation from the intended window. The early read alone authorizes nothing.
* An isolated tab watches rendered labels with a bounded observer after a click. A planner can use `browser wait_for "Archive ready"` to wait locally for an exact visible label for up to 1.8 seconds. The actor retires old actions before replanning. Password values, hidden text and cross-origin documents are excluded. A timeout never causes a second click.

### Reproduce the browser comparison on Windows

Build the release example as above. From the repository root, run the script below with PowerShell.

```powershell
.\scripts\measure-browser-latency.ps1 -Trials 5 | Export-Csv -NoTypeInformation -Path .\target\browser-latency.csv
```

The script alternates the order of the same executable's two capture modes and checks its hash, detector device, hit count and misses. Set `-MinimumSpeedup` to enforce a ratio in a controlled environment. The default only enforces correctness. Compare trial means and the p95 for each trial. Check the Streamed column to see whether Chromium supported the capture method throughout. Zero streamed frames is expected for the snapshot baseline.

The private test tab can receive JPEG compositor events instead of requesting a separate screenshot per target. SkyStrike checks receipt times, compositor order, age and dimensions. A stall falls back to snapshots. This optimization applies to the disposable CDP receiver. It does not turn on screencasting in ordinary sessions or imply similar gains in Paint, hosted inference or speech. Forcing `SKYSTRIKE_BENCH_SNAPSHOT=1` selects the original capture mode.

Design references include [BUADive's active control waits](https://github.com/AliSharjeell/BUADive/blob/5e94039b0b5ad71cf15910632b75eaae233e911a/crates/buadive-agent/src/executor.rs#L2481) and [compact UI descriptions](https://github.com/AliSharjeell/BUADive/blob/5e94039b0b5ad71cf15910632b75eaae233e911a/crates/buadive-uia/src/types.rs#L262). The local browser event reader and the safety checks are SkyStrike implementations.

## Voice and foreground recovery

In a live local session the detector keeps about 540 ms of pre-roll, such as a quiet first syllable before sustained speech. The 120 ms preview handles stop and eligible shortcuts. Longer requests use the full audio ending 340 ms after the last detected voice. SkyStrike starts decoding those samples while the endpoint detector waits. Resumed speech invalidates the preview. The final command must match the same utterance generation and captured length to reuse that work.

Parakeet receives consistent margins around speech. When the first 80 ms are quiet and steady, the recognizer estimates the background level to find the speech edges. The decoder shortens internal pauses of at least 500 ms below 1/512 of the peak amplitude to 200 ms, keeping 100 ms on each side. This changes the local inference buffer only. It does not shorten the user's pause allowance or rewrite names. A pause after the spoken words “type in” can introduce a comma. The voice command parser strips that separator while preserving punctuation inside the payload.

A manual mouse or keyboard takeover cancels pending input. An already-enabled local hands-free stream stays open for the next request. The interrupted utterance and late results cannot restart the action. Explicit Stop, double Escape and mic-off still close capture. Push-to-talk, setup, reconnect and live streaming remain excluded from takeover recovery.

When the HUD has foreground at submission, one direct Drive request may yield focus to the tracked external window. This requires the same process, creation time, handle and placement, a visible, uncloaked window and no takeover or cancellation. No minimized app is restored. A new foreground owner, lost target or changed frame stops stale input. A retry after zero effects may proceed immediately. A failed follow-up reports the prior action count.

### Reproduce on Windows

Run the following commands with the locally cached SkyStrike speech models and Windows offline synthesis. The tests use synthetic audio only. The session test uses Guide mode with no provider or input worker.

```powershell
$env:SKYSTRIKE_SPEECH_TEST_MODELS = Join-Path $env:LOCALAPPDATA 'PWDS\SkyStrike\models'
cargo test --locked -p skystrike-ui --test speech_commands -- --ignored --nocapture --test-threads=1
cargo test --locked -p skystrike-ui --lib -- synthetic_dictation_crosses_session_pause_once --ignored --nocapture --test-threads=1
```

The comparison runs the same locally synthesized clips through both the previous and current audio paths. It reports exact matches after removing punctuation, spaces and case. It includes a 20 dB attenuation and a pause of 830 ms. Results are specific to the installed synthesizer and models. A separate test uses up to three installed English voices with deterministic noise. Both sets informed the tuning. Independent human speech, real background noise, unusual names and device timing still need separate evaluation.

The Windows session fixture also tests a 1,420 ms hesitation after a dictation prefix. With a recognized unfinished clause, the current pause can extend to two seconds. Speech resuming resets the ordinary cutoff. A completed candidate already decoding at the endpoint can supply the final result only when its generation and sample count still match. A stop, takeover, superseding request or recognition timeout invalidates it. The stop channel remains independent of this reuse.

The fixture takes the Guide transcript through the instant parser and production UTF-16 batching, sends WM_CHAR to a hidden EDIT control it owns, and checks the result character for character. This exercises the payload without claiming live microphone, application launch, focus, permissions, SendInput or Notepad integration. In History, **Edit** copies a request into an empty composer. Review it before sending. **Run again** still submits immediately.

The local stage ledger records microphone interruptions, missing or filtered transcripts, skipped stale results, focus handoffs and plan error categories without adding transcript text, titles, screenshots or audio.

## Timing a selected-model turn using Paint as a test case

Use a blank Paint canvas with a freehand brush selected and check the requested model in the run inspector. In Drive, an eligible speech turn can reserve an empty isolated Codex process during recognition. It receives no user text or screen until the normal checks pass. Reuse requires matching executable, model, effort and vision mode. An unused worker expires after 15 seconds for speech and five seconds for other actions. Once claimed, startup has a three-second upper bound. A late launch does not start a competing worker. This hides some process startup time and does not preload the hosted model.

For each turn, compare submission, worker start or reuse, prompt written, first streamed text, first planned path, model reply, first stroke sent, review start and completion. The first stroke marker is a dispatch receipt at the end of a stroke. A preview, a successful send and a visually verified result are different events. A model mismatch, incomplete reply or interrupted worker must never authorize the preview. No wall-clock deadline should change the chosen model. Timeouts must report failure.

The model can provide a half outline with `sym`, add small shaded details with `ink` and reflect paired details with `mirror`. Each expands to ordinary bounded strokes. The subject, points and style come from the model. The verifier can inspect the fitted region at higher resolution while the local difference check keeps the full frame. A changed target or layout invalidates the crop.

To reproduce the offline checks on Windows, from the repository root run the following in PowerShell.

```powershell
cargo test --locked -p skystrike-core --lib -- illustration_checks
cargo test --locked -p skystrike-providers --lib -- offline_planner_streams_before_exit --nocapture
cargo test --locked -p skystrike-ui --lib -- selected_sol_rejects only_closed_strokes sketch_layers draft_preview
$env:SKYSTRIKE_TEST_CURVES = "1"
cargo test --locked -p skystrike-win --lib -- drawing_receiver --ignored --nocapture --test-threads=1
Remove-Item Env:SKYSTRIKE_TEST_CURVES
```

The receiver compares every original waypoint and the actual Windows messages in a hidden test window. The scripted curves took 1,678 ms before and 783 ms after the change in a paired debug run. Both checked 4,765 positions for 29 strokes. This excludes model calls, real Paint, desktop input injection, recognition and final review. The provider fixture uses a synthetic startup delay. Neither test establishes a live 200–500 ms response or evaluates artistic quality.

### Launch, speech and click recovery

The application catalog can resolve an exact display name to a different executable name. The second window check accepts that exact alias only with the original launch receipt, a new matching process, a unique new window and a matching foreground identity. An approximate search result cannot authorize an alternate executable for follow-up input. A launch without a Windows process handle ends promptly with a reason. After a verified handoff, the first model prompt includes that receipt and the original goal. Old pixels are discarded.

The local stage ledger distinguishes waiting for a window, timeout, ambiguous or unproven launch, verified window, policy decisions, confirmation, model prose, a question, and deferred or reported completion. A reported completion is the model's assertion. Use subsequent verification events to judge the outcome.

For stereo capture, a missing or phase-cancelled channel can be isolated before mixing. The Parakeet command path can adjust a very quiet, changing speech envelope. A blank result allows at most one additional local decode with the same recognizer if the audio qualifies. Existing nonempty transcripts are never replaced. Real microphone quality cannot be reconstructed from the stage ledger.

After a click with uncertain results the same-window review accepts one bounded discovery scroll when the original control is known. One to five signed ticks and matching Windows wheel deltas use the same dispatch units. Repeated activation, mixed-axis scrolling and greater distances remain blocked. A stroke-only batch in the bound window can proceed directly to an independent review when all checklist items are complete. The original goal, permission checks, selected model and verification requirements remain in force.

Additional offline checks on Windows use the same speech model directory as above.

```powershell
cargo test --locked -p skystrike-voice --lib -- quiet_command_synthetic --ignored --nocapture
cargo test --locked -p skystrike-providers --lib -- offline_speech_ticket offline_startup_claim --include-ignored --test-threads=1
cargo test --locked -p skystrike-win --lib -- launch_alias_requires launch_receipt_matches
cargo test --locked -p skystrike-ui --lib -- compound_paint_preserves model_strokes_can completed_sketch_routes recheck_normalizes quiet_recheck
```

### Hands-free scrolling and page edges

In the Drive HUD, say or type “scroll down” or “scroll up” to move one wheel notch immediately, pause, and repeat about every 800 ms. “Scroll down slowly” extends the interval to 1.4 seconds. “Fast scroll down” shortens it to 450 ms. Say “stop” or press Esc twice to interrupt. A spoken stop keeps an already active local listening session available for another command. The keyboard emergency stop ends the session. A new direction replaces the old motion. Changing the foreground window, taking over the mouse or keyboard, losing the input grant, or reaching 90 seconds stops the stream. Continuous scrolling requires a foreground target and unrestricted scrolling. For one wheel step say “scroll down once”. Use “scroll down a little” for two detents, “scroll down more” for eight or give an explicit count.

Only a standalone Drive request starts the new behavior. A plain scroll inside a larger instruction, a CLI action and the dry-run parser retain their finite distance. Browser scrolling depends on Windows settings, the browser and the page. “Scroll down all the way to the bottom” uses End, and “scroll up to the top” uses Home. The focused control receives the key. An editor, embedded view or nested scroll area can consume it. Infinite feeds can load more content after reaching the current bottom.

This Rust implementation follows [OpenSky 0.9.22](https://github.com/saadkamal/opensky/tree/10218b181f298fb1124752bade9632bced9e9e14) in the following areas.

| Upstream behavior | SkyStrike path |
| --- | --- |
| [Short pause and bounded speculative recognition](https://github.com/saadkamal/opensky/blob/10218b181f298fb1124752bade9632bced9e9e14/app/speech.js#L412-L424) | The existing 120 ms preview and 260 ms shortcut endpoint now allow a second preview after a short hesitation. A slow or unfinished preview suppresses that retry. The complete transcript remains available for longer tasks. |
| [Short follow-ups](https://github.com/saadkamal/opensky/blob/10218b181f298fb1124752bade9632bced9e9e14/app/commands.js#L253-L290) | The early transcript can inspect the previous successful direct scroll. The final request consumes it. “Scroll a little more” needs the same window and a recent vertical direction. A model click, search, cancellation or rejected movement supplies no direction. |
| [Direct action routing](https://github.com/saadkamal/opensky/blob/10218b181f298fb1124752bade9632bced9e9e14/app/main.js#L4448-L4471) | Complete navigation commands go through the Rust session’s local policy gate. OpenSky's ordinary one-shot scroll is extended here with a session-owned, cancellable stream. No model is selected or changed by scrolling. |
| [Response timing](https://github.com/saadkamal/opensky/blob/10218b181f298fb1124752bade9632bced9e9e14/docs/fast-voice.md) | The local test times the final audible block of synthesized speech to the first changed Chromium scroll offset. It separately checks Stop and stable offset. This excludes microphone capture, actual foreground wheel injection and display presentation. |

Each step sends one full 120-unit detent. No wheel events are sent during the reading pause. Stop remains active throughout. Missed steps never accumulate. The native injector rechecks foreground identity, process creation time, cursor hit, secure desktop and privilege on each tick. Telemetry records `scroll_started`, `scroll_stopped` and `scroll_blocked` without saving utterances or screen data. A successful wheel send alone cannot tell whether the page moved.

To repeat the combined test on Windows, set `SKYSTRIKE_SPEECH_TEST_MODELS` to the local speech model directory and run `cargo test --locked -p skystrike-ui --lib -- glide_ --include-ignored --nocapture --test-threads=1`. This uses a fixed test target and sends wheel deltas only to a temporary headless Chromium tab. The separate `wheel_receiver` test sends tagged wheel payloads as messages to an invisible Win32 test control. It never calls global SendInput.

The voice and typed paths recognize complete page-navigation requests before searching visible labels. Searching for a named destination such as “scroll down to comments” still uses the bounded search. Mixed, conditional or conflicting requests are excluded from the page-edge shortcut. Model-planned textual wheel values of one to twenty ticks per axis are translated to Windows wheel units once before policy checks. The existing native tool conversion and the five-tick limit for click recovery are unchanged.

To exercise both verification layers independently, use the local speech model directory configured above and run the following in PowerShell.

```powershell
cargo test --locked -p skystrike-ui --test speech_commands -- spoken_browser_navigation_with_parakeet --ignored --nocapture
cargo test --locked -p skystrike-win --lib -- isolated_page_outline_scroll_and_recheck --ignored --nocapture
```

The audio test synthesizes four requests at two amplitudes and requires a single correct command for each clip. The browser fixture dispatches the parsed commands via Chromium on a disposable page. It uses 100 CSS pixels per wheel detent, measures the current scroll position, and waits for the browser to finish scrolling before sending a reversal. Neither test records the microphone or dispatches operating-system input.

## Existing browser windows and reviewed tab cleanup on Windows

In Drive, a final spoken or typed command such as “Open up my browser” first checks visible and minimized application windows. The executable and window class identify browser candidates. The active candidate wins for a plain request. “Open the other browser that's already open” excludes the current one and forbids launching. An ambiguous choice asks for clarification. For a standalone focus operation, matching foreground handle, process, start time and caption completes the request. Follow-up input still requires fresh control evidence.

In a standard horizontal Chrome or Edge window, try “Close all browser tabs except Calendar and News” with two distinctive title fragments. SkyStrike requires one match per name. Check the listed tabs and number of other tabs in this window. Press physical F8 only to accept the list. The operation can discard unsaved work. For long titles the confirmation pairs each unique requested phrase with its one-based tab position. SkyStrike declines the batch if the complete review cannot fit. The feature supports up to eight keep names and 32 closures per review. It can decline grouped or pinned tabs and unsupported layouts.

The native implementation stays in browser controls outside the document. It compares the full tab order, title and runtime identifiers, then uses the verified tab Close button. A cancellation, lost foreground, changed list, ambiguous match, missing control or unconfirmed close stops the batch. There is no retry with a keyboard shortcut. Closures already verified remain in effect. The hidden browser pool is separate. No selected model or account configuration changes are needed.

### Reproducing the checks

In PowerShell at the repository root, compile the two native test binaries. The harness uses local files and a disposable desktop with temporary browser data. It never switches the interactive desktop. The UI test checks the restore, confirmation and stale-focus refusal when Windows denies foreground activation. The Windows library test exercises the actual tab controls in isolation, using the fixture process identity and simulated cancellation. It does not validate microphone input or a user's physical approval on an active desktop.

```powershell
foreach ($name in 'skystrike-ui','skystrike-win') {
    $built = cargo test --locked -p $name --lib --no-run --message-format=json |
        ForEach-Object { $_ | ConvertFrom-Json } |
        Where-Object { $_.executable -and $_.profile.test -and $_.target.name -eq $name.Replace('-','_') }
    if ($LASTEXITCODE -ne 0 -or @($built).Count -ne 1) { throw "Test build failed" }
    foreach ($browser in 'chrome','edge') {
        & ./scripts/test-visible-tabs.ps1 -Probe $built.executable -Variant $browser
    }
}
```

With the local speech models available, run `cargo test --locked -p skystrike-ui --test speech_commands -- spoken_browser_ --ignored --nocapture --test-threads=1`. The two tests use offline synthetic speech at full and reduced volume. Report decode time separately from endpointing, approval, tab-strip inspection and closure verification.

### Spoken application names

The Windows launcher ranks installed applications using the requested name, executable stem and spelling variants. It can also drop a spoken publisher from a small set of Windows inbox apps. For example, “Open Microsoft Paint”, “MS Paint” and “Windows Paint” resolve to `mspaint`. A close call between different apps asks for the full name. An unresolved multiword name stops before shell execution. The launcher checks the resolved target for a higher permission requirement. Compound commands still go through planning.

### Playback filtering on Windows

While the microphone is open, SkyStrike uses [WASAPI loopback](https://learn.microsoft.com/en-us/windows/win32/coreaudio/loopback-recording) for the default output. The listening menu indicates whether the reference stream is available. SkyStrike compares 20 ms of microphone audio at a time with up to 400 ms of recent output kept in memory. A short look-ahead aligns packets. Strong matches are suppressed, including nearby reflections. A separate voice can still interrupt. The filter runs before voice detection, recognition and live audio forwarding. SkyStrike does not inspect browser tabs, save the loopback stream or send that stream to the selected model.

The reference stream closes with the microphone. SkyStrike checks the default output every two seconds and falls back to ordinary mic capture if loopback is unavailable. The filter cannot identify a speaker or reliably remove a TV, another person or audio playing through a different output device. Acoustic distortion, device processing, quiet speech or reverberation can still cause mistakes. A headset can help when playback leaks through.

For an offline check with `SKYSTRIKE_SPEECH_TEST_MODELS` set, run `cargo test --locked -p skystrike-ui --test speech_commands -- speaker_reference_conflicting_commands --ignored --nocapture --test-threads=1`. Two installed English voices simulate conflicting commands. The test compares unfiltered playback, delayed and reflected playback, and overlapping instructions through Silero and Parakeet. It uses no real microphone or speaker endpoint. The `skystrike-voice` tests cover packet boundaries, stale reference state and missing devices separately.

### Finishing a multi-step request

After a verified launch or focus change, SkyStrike can retain the rest of the request for the selected planner. It binds that work to the new window. The reviewer sees the original goal. A bare completion claim cannot stand in for an outstanding action. A malformed response can cost one additional planning request before dispatch, provided the same window and frame are still valid. A successful effect is never replayed by that retry. After an uncertain click the next step depends on evidence from the current controls and page. Old coordinates and the unexecuted part of a stale plan are discarded.

During active work, hands-free mode can filter unrelated narration. Use Stop to interrupt. Addressing SkyStrike directly or using push-to-talk can submit a new instruction. Manual takeover or a changed window can stop the task. The stage ledger distinguishes `ambient_speech_ignored`, `plan_retry`, `correction_requested` and `review_passed`. Dispatch by itself does not prove that a visual goal was met.

For freehand work, a correction can reuse a validated canvas reference only in the same view. It still needs a complete plan and independent review. The selected model supplies the paths. The application launcher can resolve real product names and spelling variations, but the drawing planner and recovery use the same rules across applications and subjects.

### Quick setup and the floating HUD

Open **Settings → Voice & Models → Listening → Review quick setup** to revisit the model, voice and controls steps. Examples put text in the composer for review. The steps leave the model, microphone and action permissions up to you. The overlay shows progress during a turn and keeps Stop accessible in narrow layouts.

### Visible web research

A request such as “In my browser, look up ocean currents on Google, read a result and summarize it” can use the following shared tools. No single verb sets a fixed task duration.

* `browser search "ocean currents"` proposes opening an encoded query through the default browser. The model can choose Google, Bing, DuckDuckGo or Brave. Search sends the query to the engine. SkyStrike requires a contiguous phrase from the request and rejects certain private or URL-like inputs. Those checks cannot guarantee that a query is public.
* `browser follow "Ocean currents explained"` requires a unique visible link in a known document. SkyStrike checks the result, document identity and position against a fresh accessibility snapshot before the ordinary guarded click. A changed link can require a new observation. If approval was already requested, a changed target invalidates that approval.
* `browser activate_tab "Harbor timetable"` selects an existing horizontal tab by its full visible title. It requires stable identities and matching geometry, enough room for an unambiguous click and a current native tab from the same Chrome, Edge or Brave process. A different control in the page with the same title cannot stand in for a browser tab. The additional native check runs before input with a 500 ms limit. The isolated browser uses a different command, `switch_tab`.
* The model can compare up to three recent excerpts from this turn on the same browser window and model route. These are untrusted text. A previous excerpt cannot authorize a click. Browser accessibility settings, page structure and whether the model actually chooses these tools affect the outcome.
* The separate isolated browser supports scoped control names such as `in South > Details` for pages with duplicate labels. It can inspect form options, select, type and recheck the page. Its downloads and file copies still need the normal policy checks.

Run the two local browser checks below on Windows with Chromium available. The first uses browser geometry and synthetic model output. The second checks the isolated browser. The disposable desktop procedure above also checks Windows accessibility on local Chrome and Edge pages. These tests send no hosted inference requests.

```powershell
cargo test --locked -p skystrike-ui --lib -- browser_result_receiver_rejects_drift --ignored --nocapture --test-threads=1
cargo test --locked -p skystrike-win --lib -- isolated_page_outline_scroll_and_recheck --ignored --nocapture --test-threads=1
```
