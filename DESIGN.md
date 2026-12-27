---
name: SkyStrike
description: PWDS 2026 Dark-Studio single-screen Windows voice companion and desktop automation cockpit
colors:
  studio-canvas: "#111318"
  studio-panel: "#181b22"
  studio-surface: "#20242e"
  optical-viewport: "#0c0e13"
  studio-border: "#2a303d"
  ink-primary: "#f3f5f8"
  ink-secondary: "#b0b8c6"
  ink-muted: "#8b95a7"
  strike-orange: "#f97316"
  strike-orange-text: "#fb923c"
  strike-obsidian: "#0b0d11"
  telemetry-sky: "#38bdf8"
  status-ready: "#22c55e"
  status-warn: "#fbbf24"
  status-danger: "#f87171"
  light-canvas: "#ffffff"
  light-panel: "#f3f4f6"
  light-border: "#d1d5db"
  light-ink: "#111827"
  light-orange: "#c2410c"
  light-sky: "#0369a1"
typography:
  display:
    fontFamily: "Segoe UI Bold, Segoe UI, sans-serif"
    fontSize: "22px"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.02em"
  heading:
    fontFamily: "Segoe UI Semibold, Segoe UI, sans-serif"
    fontSize: "16px"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.01em"
  body:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0em"
  control:
    fontFamily: "Segoe UI Semibold, Segoe UI, sans-serif"
    fontSize: "13.5px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "0em"
  caption:
    fontFamily: "Segoe UI, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.35
    letterSpacing: "0em"
  mono:
    fontFamily: "Cascadia Mono, Consolas, monospace"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: "0em"
rounded:
  sm: "6px"
  md: "10px"
  lg: "14px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.strike-orange}"
    textColor: "{colors.strike-obsidian}"
    rounded: "{rounded.sm}"
    padding: "8px 16px"
  composer-bar:
    backgroundColor: "{colors.studio-panel}"
    textColor: "{colors.ink-primary}"
    rounded: "16px"
    padding: "12px"
  status-pill:
    backgroundColor: "{colors.studio-panel}"
    textColor: "{colors.ink-secondary}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
---

# SkyStrike v0.3.1 design system

## Voice companion

This is an operating surface for a Windows desktop. The primary task is to speak or type a request. Use the existing Dark-Studio palette with Dark, Light and System choices in Settings. Put advanced configuration behind the controls that use it.

## Layout

- The header contains the SkyStrike mark, wordmark, a small status dot with readable state, the execution mode and Settings. Drive requires an explicit selection. Keep physical F8 and Escape instructions visible during confirmation.
- The empty workspace centers a microphone orb and the Right Ctrl hint. A single optional local voice offer shows the remaining download size. Progress replaces the offer during setup. Once ready, the offer disappears. The former checklist and starter commands competed with the input. Keep tests and previews available in the microphone and speaker menus.
- Recede the orb with a short ease-out when the first turn arrives. Center the independently scrolling feed within 720 logical pixels. Align user requests right. Keep replies flat, with the actual model or command path, input and playback attribution below each answer. Detailed timing and provider information are available on hover.
- Center one rounded composer within 864 logical pixels. Use 16 px outer gutters and a 16 px radius. Place the input and orange **Run** action above three 30 px controls for model, listening and speaking. The right side contains the tracked target, Numbers and Stop. Move these controls to a separate line when their measured widths require it.
- Open the model picker immediately above the composer. A 168 px column shows Favorites, installed or configured providers, Instant only and Add provider. Search all available providers. Keep the search field, custom ID, effort, Test, Refresh and cloud disclosure in view while the list scrolls. Show the provider beside the exact model ID in mixed results. Use a separate pane for setup. Preserve long values on hover.

## Interaction

- Model selection takes effect on click. Show measured verification latency after a successful inference. A failed request offers a return to the previous choice. Discovery and saved preferences alone cannot establish verification.
- Show “Cloud models receive your prompt and visible window context.” beside model selection. Selecting a Cloud row approves its displayed destination. Require separate approval for an automatic cloud choice or an unknown location.
- Use the same 1.5 px vector stroke for the microphone, speaker, star, plus, check and chevrons. Use full tints and outlines for selection and visible focus. Focus search on opening the picker. Return focus to the composer on selection or dismissal. Escape or an outside click dismisses a picker. Keep settings for voice, providers, safety, workflows and diagnostics separate from the feed.
- Check both themes at 1280×800, 960×640 and 640×480. Validate the empty workspace, a conversation, active input, missing devices, failed requests, setup progress and keyboard focus. Screenshot fixtures are isolated from live sessions.

## Color and typography

Use Strike orange `#f97316` with obsidian ink for Run in either theme. Sky blue marks voice and selected controls. Pair semantic dots with text. Target WCAG AA contrast of 4.5∶1 for body and placeholder text and 3∶1 for functional graphics in both themes.

Load Segoe UI, Semibold and Bold once per context. Use 16–20 px headings, 14–15 px model and conversation text, 13 px controls and 12 px captions. Reserve Cascadia Mono or Consolas for technical diagnostics.
