# SkyStrike Attribution & Third-Party Notices

SkyStrike is an original MIT-licensed native Rust + `SkyProto` Windows 11 desktop and voice agent in the **PWDS Strike** suite (`ProWebDevSolutions`, Catalog #27). It fuses verified architectural mechanisms, safety policies, and native Win32 primitives from the following MIT-licensed upstream projects:

| Upstream Project | Author / Maintainer | License | Adopted Patterns & Mechanisms |
| --- | --- | --- | --- |
| [`saadkamal/opensky`](https://github.com/saadkamal/opensky) (`v0.9.17`) | Saad Kamal & OpenSky contributors | MIT | 9-route BYOK key-prefix auto-router, hardened `codex app-server` subscription integration, `260 ms` speculative early-STT shortcut timing, `patchMatches` `240×108` L1 RGB pre-click guard, coarse-to-fine `zoom`, `ClipCursor` `1×1` dual-pointer coexistence, `TokenIntegrityLevel` UIPI check, parameterized `{{field}}` workflows, and `show numbers` UIA badge indexing. |
| [`walidboulanouar/freefall`](https://github.com/walidboulanouar/freefall) (`v0.3.1+`) | Walid Boulanouar & Freefall contributors | MIT | Streaming 1-command-per-line DSL (`LineParser`), concurrent `prefetch_risk` safety evaluation, `<10 µs` `instant.match` fast-path grammar, `1.0 s` rolling partial-utterance intent trigger, `--private APP` `(pid, start_time)` background automation, pre-JPEG password-manager HWND blackout, `120 s` HTTP keep-alive pool + `finish_later()` SSE socket drain, full-duplex `PlaybackMatch` & `TranscriptEcho` echo suppression, and guarded MCP integration. |
| [`colonelpanic8/freefall`](https://github.com/colonelpanic8/freefall) (`v0.18.1`) | Ivan Malison & contributors | MIT | `IDXGIOutputDuplication` persistent staging capture, scRGB FP16 HDR→SDR LUT tonemapping, non-destructive in-place cursor compositing, per-monitor `tiny-skia` + `UpdateLayeredWindowIndirect` click-through ink overlay, `THREAD_PRIORITY_HIGHEST` LL hooks with `LostRelease` UAC guard, and low-overhead binary media transport principles. |
| [`GeekLuffy/ZeroDrag`](https://github.com/GeekLuffy/ZeroDrag) (`v1.5.0`) | ZeroDrag Contributors | MIT | DXGI `GetFrameDirtyRects` 0-ms idle skip, UIA `IsPassword +4 px` pre-JPEG redaction, verified `WDA_EXCLUDEFROMCAPTURE` readback, Job-Object `--uia-worker` (`1,100 ms` hang kill), `+`/`~`/`-` UIA delta diffs (`compute_uia_delta`), 32-UTF16 batched `SendInput`, `<=400 ms` `Esc×2` + physical `F8` hardware confirm hooks, and DPAPI Windows Credential Manager vault. |

## First-Party PWDS Strike Assets

| Asset Path | Provenance & Notes |
| --- | --- |
| `assets/branding/SkyStrike.png` | Approved v2 Nano Banana `512×512` RGBA rounded-tile brand mark (verified in `assets/branding/provenance.json`). |
| `assets/branding/SkyStrike.ico` | 7-size Windows ICO (`16, 24, 32, 48, 64, 128, 256 px`) embedded into `skystrike.exe` via `apps/skystrike/build.rs`. |
| `assets/branding/SkyStrike-128.rgba` | Exact `65,536`-byte `128×128` RGBA derivative embedded into the desktop HUD window icon via `include_bytes!`. |
| `assets/branding/PWDS-logo.png`, `PWDS-logo-orange.svg` | Official ProWebDevSolutions publisher marks used in `Help > About`. |
