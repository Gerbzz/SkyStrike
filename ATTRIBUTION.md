# SkyStrike Attribution & Third-Party Notices

SkyStrike is an original MIT-licensed native Rust + `SkyProto` Windows 11 desktop and voice agent in the **PWDS Strike** suite (`ProWebDevSolutions`, Catalog #27). It fuses verified architectural mechanisms, safety policies, and native Win32 primitives from the following MIT-licensed upstream projects:

| Upstream Project | Author / Maintainer | License | Adopted Patterns & Mechanisms |
| --- | --- | --- | --- |
| [`saadkamal/opensky`](https://github.com/saadkamal/opensky) (`v0.9.17` and [`0.9.22`](https://github.com/saadkamal/opensky/tree/10218b181f298fb1124752bade9632bced9e9e14)) | Saad Kamal & OpenSky contributors | MIT | 9-route BYOK key-prefix auto-router, hardened `codex app-server` subscription integration, bounded voice previews, local scroll follow-ups, `260 ms` speculative early-STT shortcut timing, `patchMatches` `240×108` L1 RGB pre-click guard, coarse-to-fine `zoom`, `ClipCursor` `1×1` dual-pointer coexistence, `TokenIntegrityLevel` UIPI check, parameterized `{{field}}` workflows, and `show numbers` UIA badge indexing. |
| [`walidboulanouar/freefall`](https://github.com/walidboulanouar/freefall) (`v0.3.1+`) | Walid Boulanouar & Freefall contributors | MIT | Streaming 1-command-per-line DSL (`LineParser`), concurrent `prefetch_risk` safety evaluation, `<10 µs` `instant.match` fast-path grammar, `1.0 s` rolling partial-utterance intent trigger, `--private APP` `(pid, start_time)` background automation, pre-JPEG password-manager HWND blackout, `120 s` HTTP keep-alive pool + `finish_later()` SSE socket drain, full-duplex `PlaybackMatch` & `TranscriptEcho` echo suppression, and guarded MCP integration. |
| [`colonelpanic8/freefall`](https://github.com/colonelpanic8/freefall) (`v0.18.1`) | Ivan Malison & contributors | MIT | `IDXGIOutputDuplication` persistent staging capture, scRGB FP16 HDR→SDR LUT tonemapping, non-destructive in-place cursor compositing, per-monitor `tiny-skia` + `UpdateLayeredWindowIndirect` click-through ink overlay, `THREAD_PRIORITY_HIGHEST` LL hooks with `LostRelease` UAC guard, and low-overhead binary media transport principles. |
| [`GeekLuffy/ZeroDrag`](https://github.com/GeekLuffy/ZeroDrag) (`v1.5.0`) | ZeroDrag Contributors | MIT | DXGI `GetFrameDirtyRects` 0-ms idle skip, UIA `IsPassword +4 px` pre-JPEG redaction, verified `WDA_EXCLUDEFROMCAPTURE` readback, Job-Object `--uia-worker` (`1,100 ms` hang kill), `+`/`~`/`-` UIA delta diffs (`compute_uia_delta`), 32-UTF16 batched `SendInput`, `<=400 ms` `Esc×2` + physical `F8` hardware confirm hooks, and DPAPI Windows Credential Manager vault. |
| [`cjpais/Handy`](https://github.com/cjpais/Handy) & [`cjpais/transcribe-rs`](https://github.com/cjpais/transcribe-rs) (`v0.3.12`) | CJ Pais & Handy Contributors | MIT | Multi-engine local ONNX STT architecture (Parakeet V3 INT8 TDT, Moonshine Base, Whisper fallback), Silero VAD v4 neural ONNX voice activity detection, dynamic DirectML/CUDA ONNX Runtime session tuning, and local `.tar.gz` speech model registry. |
| [NVIDIA `parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | NVIDIA | CC-BY-4.0 | Recommended default multilingual INT8 ONNX FastConformer-TDT automatic speech recognition model (~20× real-time CPU, `<50 ms` DirectML/CUDA). |
| [`algesten/str0m`](https://github.com/algesten/str0m) (`v0.26.0`) | Martin Algesten & contributors | MIT / Apache-2.0 | Pure-Rust Sans-IO WebRTC media engine powering native SDP offer/answer negotiation, DTLS/SRTP (`48 kHz` Opus + `90 kHz` H.264), and `dcid=0` SCTP DataChannel transport. |
| [`pykeio/earshot`](https://github.com/pykeio/earshot) (`v2.0.0`) | pykeio & contributors | MIT | Pure-Rust WebRTC neural VAD frame detector (`16 ms` frames @ `16 kHz`) paired with Silero ONNX VAD. |
| [Kokoro-82M ONNX (`kokoro-onnx`)](https://github.com/thewh1teagle/kokoro-onnx) | hexgrad / thewh1teagle | Apache-2.0 | Optional downloadable local neural TTS model slot complementing native built-in Windows OneCore spoken voice-back. |

## First-Party PWDS Strike Assets

| Asset Path | Provenance & Notes |
| --- | --- |
| `assets/branding/SkyStrike.png` | Approved v2 Nano Banana `512×512` RGBA rounded-tile brand mark (verified in `assets/branding/provenance.json`). |
| `assets/branding/SkyStrike.ico` | 7-size Windows ICO (`16, 24, 32, 48, 64, 128, 256 px`) embedded into `skystrike.exe` via `apps/skystrike/build.rs`. |
| `assets/branding/SkyStrike-128.rgba` | Exact `65,536`-byte `128×128` RGBA derivative embedded into the desktop HUD window icon via `include_bytes!`. |
| `assets/branding/PWDS-logo.png`, `PWDS-logo-orange.svg` | Official ProWebDevSolutions publisher marks used in `Help > About`. |
