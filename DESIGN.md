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

# Design System: SkyStrike

## Overview

**Creative North Star: "The Acoustic Cockpit"**

SkyStrike is an Operate-mode native Windows voice companion. Rather than exposing engineering subsystems as a multi-tab developer dashboard, the default surface removes all chrome except what helps a person start talking, confirm what SkyStrike heard, and control desktop execution safely.

The aesthetic pairs PWDS 2026 Dark-Studio architectural slate surfaces (`#111318` canvas, `#181b22` header/cards, `#20242e` interactive surfaces) with Strike Orange (`#f97316`) exclusively for active primary triggers and target highlights, and Sky-Cyan (`#38bdf8`) for live acoustic, VAD, and voice-setup telemetry.

**Key Characteristics:**
- Single-screen Voice Companion center stage (`max-width: 760px`) with zero left-rail subsystem clutter.
- Custom-painted animated Voice Orb (`144×144 px`, `120×120 px` in compact viewports) acting as the unmistakable primary call to action, setup progress ring, and real-time audio visualizer.
- Quiet progressive disclosure: all engine tuning, BYOK key routing, safety hooks, workflows, MCP tools, and SkyProto diagnostics live inside an uncluttered Settings drawer.
- Plain, active-voice human copy with zero bracketed ASCII badges (`[STT]`, `[OK]`) and zero raw Rust debug dumps.

## Colors

Restrained Dark-Studio palette with first-class Light and System variants; every foreground/background pairing passes WCAG AA (`>= 4.5:1` text, `>= 3.0:1` interactive/graphics).

### Primary & Telemetry Accents
- **Strike Orange** (`#f97316` Dark / `#c2410c` Light): Primary action fills (`Send`, active listening orb rings, overlay target reticles) paired with **Strike Obsidian** (`#0b0d11`) or white ink.
- **Strike Text Accent** (`#fb923c` Dark / `#9a3412` Light): High-contrast inline accent labels and links.
- **Telemetry Sky** (`#38bdf8` Dark / `#0369a1` Light): Passive readiness halo, speaking-back harmonic pulse, and download progress arc.

### Neutrals & Semantic States
- **Studio Canvas** (`#111318` Dark / `#ffffff` Light): Root application canvas providing maximum separation behind the Voice Orb.
- **Studio Panel** (`#181b22` Dark / `#f3f4f6` Light): Top header, bottom composer dock, and Settings navigation strips.
- **Studio Surface** (`#20242e` Dark / `#ffffff` Light): Elevated cards, conversation bubbles, and input containers.
- **Optical Viewport** (`#0c0e13`): Deep optical backing for screen-preview and overlay readouts.
- **Semantic Status** (`#22c55e` Ready / `#fbbf24` Review / `#f87171` Stopped on Dark; `#147a38` / `#9a3412` / `#b91c1c` on Light): Always paired with an explicit geometric dot or verb label, never color alone.

**The Accent Restraint Rule.** Strike Orange marks only the single primary action in view, active listening state, or the live desktop target reticle; inactive tabs and secondary controls stay neutral slate.

## Typography

**UI / Display / Mono Fonts:** Windows native `Segoe UI` (`segoeui.ttf`) for body and controls, `Segoe UI Semibold` (`seguisb.ttf`) and `Segoe UI Bold` (`segoeuib.ttf`) for section titles and hero prompts, and `Cascadia Mono` (`CascadiaMono.ttf`, fallback `consola.ttf`) strictly for DSL lines, bounds, and tabular latency metrics. Fonts are loaded once per context initialization rather than per frame.

### Hierarchy
- **Display** (`22px`, Bold, `-0.02em`): Primary hero state prompt below the Voice Orb and Settings view headers.
- **Heading** (`16px`, Semibold, `-0.01em`): Top bar brand title and Settings section headers.
- **Body** (`14px`, Regular, `1.45` line height): Conversation transcripts, spoken replies, and onboarding explanations (`65–75ch` comfortable measure).
- **Control** (`13.5px`, Semibold): Buttons, segmented pills, and composer text.
- **Caption / Telemetry** (`12px`, Regular / Mono): Timings, model sizes, and micro-status hints.

## Layout

- **Primary Voice Companion:**
  - Top bar (`52px` height): App icon + title + live status pill on the left; `Dry-Run`, `Speak Back`, `Theme`, and `Settings` on the right (`<= 4` right-side controls).
  - Center stage (`max-width: 760px`, `24px` outer breathing room): Centered animated Voice Orb -> inline progress / setup card -> scrollable Conversation & Action Feed with generous `16px` vertical cadence.
  - Bottom dock (`12px` inner padding): Full-width rounded command composer (`"Say or type what you want SkyStrike to do…"`) + primary `Run` button + quiet micro-status footer.
- **Settings Surface:** Triggered solely by `Settings` (or `Ctrl+Shift+P`), featuring `← Back to SkyStrike` and five focused categories (`Voice & Models`, `AI & Keys`, `Safety & Privacy`, `Workflows & Tools`, `Diagnostics`).

## Elevation & Depth

Tonal layering + crisp `1px` structural borders (`#2a303d` Dark / `#d1d5db` Light) establish depth on the main canvas without drop-shadow clutter. Soft ambient elevation is reserved for floating modals (`Command Palette`, `About`, and the Win32 layered desktop pill).

**The No-Nesting Rule.** Never place a bordered card inside another bordered card (`ui.group` inside `studio_card`). Use spacing (`8px` / `12px`) and subtle surface shifts (`#181b22` → `#20242e`) instead.

## Shapes

- **Window & Cards:** `10px`–`14px` corner radius (`CornerRadius::same(10)` / `12`).
- **Buttons & Inputs:** `8px` corner radius (`CornerRadius::same(8)`) for clean clickable rectangles; `CornerRadius::same(20)` pills for compact status chips, quick-try suggestions, and the Win32 Stop/Confirm overlay bar.
- **Voice Orb & Overlay Reticles:** Anti-aliased vector geometry painted via `egui::Painter` and `tiny-skia` (`PathBuilder`), featuring smooth corner brackets for target UI elements and concentric crosshair rings for click targets.

## Components

- **Animated Voice Orb:** `144×144 px` (`120×120 px` compact) custom-painted interactive trigger with live VU audio rings (orange when listening, sky-cyan when speaking or downloading, subtle slate/sky halo when ready, crimson when halted).
- **First-Time Voice Setup Card:** Shown when local voice weights are missing and unapproved; breaks down `Parakeet V3 INT8` (`~660 MB`), `Silero VAD v4` (`~2 MB`), and `ONNX Runtime` (`~20 MB`), requires explicit consent checkbox approval, and collapses seamlessly into the orb progress ring once `Download & Enable Voice` is clicked.
- **Conversation Turn Row:** Flat-hierarchy bubble (`User` aligned right on `#20242e`; `SkyStrike` aligned left with colored 3px semantic indicator dot, plain-English action result, spoken reply text, and quiet tabular latency caption).
- **Inline Setup Banner:** Single dismissible card appearing only when an AI key/local LLM is missing for a complex request, supporting direct key paste + DPAPI Vault save and 1-click ChatGPT sign-in.
- **Command Composer:** Single-line Enter-to-run input with subtle `Right Ctrl` hint and Strike Orange primary send button.
- **Win32 Layered Overlay (`tiny-skia`):** Rounded dark-slate Stop (`Esc×2`) / Confirm (`F8`) floating pill (`WM_NCHITTEST` `HTCLIENT`), rounded number badges, and high-contrast orange-on-dark-halo target corner brackets (`WDA_EXCLUDEFROMCAPTURE` verified).

## Do's and Don'ts

### Do:
- **Do** keep the primary window focused on ONE centered Voice Orb, ONE conversation feed, and ONE command input.
- **Do** request explicit 1-click consent before downloading ONNX Runtime (`1.24.2`), Silero VAD v4, and Parakeet V3 INT8 (`~680 MB`), then provision smoothly in the background with inline progress.
- **Do** translate every `ActionCommand` into plain English (`"Scrolled down"`, `"Opened Notepad"`) in the conversation feed.
- **Do** paint vector icons and status indicators cleanly with `egui::Painter` instead of ASCII or emoji workarounds.

### Don't:
- **Don't** place a multi-tab developer sidebar on the main screen.
- **Don't** display ALL-CAPS eyebrow kickers, bracketed `[STT]`/`[CMD]`/`[ALLOW]` tags, or raw `{cmd:?}` Rust debug strings in primary views.
- **Don't** load fonts from disk on every frame (`install_system_fonts` runs once per `egui::Context`).
- **Don't** surface raw internal bridge error strings when voice setup simply needs to download or wait.
