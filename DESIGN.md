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
    backgroundColor: "{colors.studio-surface}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.lg}"
    padding: "10px 14px"
  status-pill:
    backgroundColor: "{colors.studio-panel}"
    textColor: "{colors.ink-secondary}"
    rounded: "{rounded.pill}"
    padding: "4px 10px"
---

# SkyStrike v0.3.1 design system

## Voice Companion

The native Windows workspace uses PWDS 2026 Dark-Studio with Dark, Light and System themes. Use one compact microphone orb, one persistent Active Stack, one conversation feed and one bottom composer. Keep engineering controls in Settings. Use sentence case, plain-language actions and accessible status text beside color indicators.

## Layout

- The top bar carries the brand, current state, execution mode, spoken-reply toggle, theme and Settings. Compact widths keep mute available through Speaking.
- Center the workspace within 740 logical pixels. Use the 108 px orb above its prompt on the ready screen. First run and compact windows use an 88 or 70 px orb beside the prompt. Sky blue marks voice readiness and progress. Orange marks the primary action and live input.
- Keep the Active Stack above the scrolling region. The first row shows **AI brain**, provider, exact model, Local or Cloud and test status. Place pinned shortcuts directly underneath in a single horizontally scrollable strip. Listening and Speaking share equal widths on the second row. Each button includes a semantic dot, text and a chevron.
- Use a 12 px corner radius, 1 px border and 8 px horizontal gap for stack cards. Use 56 and 54 px row heights, tightening to 48 and 46 px for compact windows. Keep model and voice names legible and expose long values on hover.
- The feed scrolls independently of the stack and composer. Conversational replies carry 12 px attribution. At 640×480 use flat conversation rows and preserve starter commands. Test 960×640 and 1280×800 as well.
- The bottom dock keeps typed input, Numbers, Run or Stop, target and keyboard hints reachable. New users start with Dry-Run previews. During confirmation, keep the summary and F8 and Escape instructions in view.

## Interaction and states

- Anchor switchers to the corresponding stack control. One click selects a model or voice. Close on Escape or outside click. Brain includes search, grouped local and cloud choices, pins, test, refresh and key management. A failed test displays the reason and an explicit rollback when available.
- Show **Configured · Not tested** after restoring a model, **Testing…** during inference and **Verified** with measured latency only after success. Distinguish missing or rejected credentials, unavailable models and offline services.
- Show “Cloud models receive your prompt and visible window context.” before first cloud use. Keep the disclosure visible for cloud selections.
- Inline setup covers optional AI, local listening and a safe microphone and playback check. Keep the composer usable while files download. Display measured remaining MB and staged progress from checking through ONNX Runtime, Silero VAD, speech weights and loading. Allow dismissal and resumption from Settings.
- Report the engine and accelerator that loaded. List installed Windows voices and mute. Mic failures offer Windows microphone settings and retry. The native overlay shows real numbered controls and action highlights.

## Color and typography

Dark and light stack panels use `#181b22` and `#f3f4f6` with `#2a303d` and `#d1d5db` borders. Reserve Strike orange (`#f97316` dark, `#c2410c` light) for active controls and telemetry sky (`#38bdf8` dark, `#0369a1` light) for voice and selection. Pair status dots with explicit labels. Target WCAG AA contrast of 4.5∶1 for text and 3∶1 for functional graphics in both palettes.

Load Segoe UI, Semibold and Bold once per context. Use 18–21 px display text, 14 px model and conversation text, 12–13.5 px controls and 12 px captions. Reserve Cascadia Mono or Consolas for technical diagnostics. Use restrained borders, vector microphone and chevron glyphs, rounded buttons and shallow elevation for popovers.
