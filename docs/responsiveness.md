# Browser discovery, local vision and response timing

## Using the app

* Try “pull up Discord”, “fire up calculator” or “go back one tab”. Browser navigation shortcuts require a recognized browser. Instant commands still run through the session's existing mode and permission checks.
* In Drive with an ordinary browser focused, try “scroll up until you see export”, “scroll down to comments” or “look through this page for shipping”. This search only looks for words in visible accessibility labels. It keeps the same window and title, checks for takeover and protected targets, runs at most eight scrolls, checks unchanged views again and can reverse direction. It never clicks a search result by itself. Dynamic content, browser chrome and missing accessibility data can limit results.
* In Drive, “point at the blue circle” uses a local binary shape classifier with GPU scoring when available. The detector handles a limited palette and a few shapes. Visual clicks require a unique enabled, identifiable UI control centered on the match and ordinary target validation. Otherwise a match is marked without clicking. This is not a language model or unrestricted automatic pointing.
* Use the existing Stop or physical interrupt for cancellation. Guide, Dry-Run, private sessions and preview-only routes keep their restrictions.

## Checking what happened after a click

Open **Diagnostics → Run inspector**, choose the turn and look for the proposed actions, dispatch and verification messages. The outline shows the first eight action types in each batch and the count of any others. “Discarded after click” lists commands that will not run, including any premature completion report. “None” means the batch had no more commands. The model might have intended to inspect another frame before proposing more. These outline events live in the session and omit parameters, typed text, URLs and prompts. The on-disk action history cannot reconstruct a model's unused steps.

In an ordinary Drive turn, an inconclusive click region can trigger one extra check of the original named control. For a supported single click, SkyStrike discards the old batch, waits up to 650 ms for a new accessibility snapshot and compares the same window, runtime identity, label, role, bounds and control state. A real checked, selected or expanded state transition can trigger a fresh planning round subject to the existing permissions, consent and budget. That observation alone never establishes task completion. The original click is not retried. Repeated clicks on the same target are guarded during the rest of that turn.

Missing or ambiguous controls, missing pixels, a stale snapshot, a window change or a stop cannot authorize another step. When SkyStrike stops on an uncertain click it also clears pending requests. A moving view or an app that exposes no accessible controls can still be inconclusive. These checks do not provide a way to automate restricted games.

## How models can use the tools

The common planner accepts both the text DSL and validated native browser calls. Native calls take an operation, a target and an optional second value. Native browser operations are standalone. A new action never acquires input authority from a partial model response. The service still needs to return a complete response with acceptable model identification. Some providers only support preview.

| Operation | Effect |
| --- | --- |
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
