---
name: "Brief-to-Shortlist Copilot"
description: "Crisp, high-trust recruiting copilot design system with Charcoal & Crimson Ink accents, Outfit & Hanken Grotesk typography, and hairline tonal layering."
---

## Overview

Brief-to-Shortlist Copilot is designed for recruitment teams reviewing candidate shortlists in fast-paced demos and daily hiring workflows. The visual language is **Editorial & Structured**: a clean, light-first workspace anchored by deep crimson-ink primary actions, cool teal secondary highlights, and crisp hairline borders that keep dense candidate evidence scannable without visual noise.

## Colors

The palette pairs a deep **Crimson Ink** primary (`#780026` / `#9F1239`) for decisive workflow actions ("Parse Brief", "Approve and Export CSV") with a **Deep Teal** secondary (`#006A63`) for verified status, funnel progression, and synthetic-data trust indicators. Neutral surfaces step cleanly from `#FBF8FC` canvas to `#FFFFFF` elevated cards, using `#E4E1E6` for crisp hairline dividers.

- **Primary:** Reserved for primary workflow triggers and active rank indicators.
- **Secondary:** Used for positive verification, funnel stages, and structured requirement tags.
- **Warning & Highlight:** Reserved exclusively for "Verify on call" flags and verbatim CV keyword highlights—never used decoratively.

```yaml
colors:
  warning: "#B45309"
  on-warning: "#FFFFFF"
  warning-container: "#FEF3C7"
  on-warning-container: "#78350F"
  success: "#047857"
  on-success: "#FFFFFF"
  success-container: "#D1FAE5"
  on-success-container: "#064E3B"
  highlight-bg: "#FEF08A"
  on-highlight-bg: "#422006"
  light:
    primary: "#780026"
    on-primary: "#FFFFFF"
    primary-container: "#9F1239"
    on-primary-container: "#FFADB6"
    secondary: "#006A63"
    on-secondary: "#FFFFFF"
    secondary-container: "#99EFE5"
    on-secondary-container: "#006F67"
    tertiary: "#004231"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#005C45"
    on-tertiary-container: "#88D2B5"
    error: "#BA1A1A"
    on-error: "#FFFFFF"
    error-container: "#FFDAD6"
    on-error-container: "#93000A"
    background: "#FBF8FC"
    on-background: "#1B1B1E"
    surface: "#FBF8FC"
    surface-dim: "#DCD9DD"
    surface-bright: "#FFFFFF"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#F6F2F7"
    surface-container: "#F0EDF1"
    surface-container-high: "#EAE7EB"
    surface-container-highest: "#E4E1E6"
    on-surface: "#1B1B1E"
    surface-variant: "#F3F0F4"
    on-surface-variant: "#47464A"
    outline: "#78767A"
    outline-variant: "#E4E1E6"
    inverse-surface: "#303033"
    inverse-on-surface: "#F3F0F4"
    inverse-primary: "#FFB2BA"
  dark:
    primary: "#FFB2BA"
    on-primary: "#670020"
    primary-container: "#9F1239"
    on-primary-container: "#FFADB6"
    secondary: "#80D5CB"
    on-secondary: "#003733"
    secondary-container: "#007068"
    on-secondary-container: "#9AF0E5"
    tertiary: "#8BD5B8"
    on-tertiary: "#003829"
    tertiary-container: "#005C45"
    on-tertiary-container: "#88D2B5"
    error: "#FFB4AB"
    on-error: "#690005"
    error-container: "#93000A"
    on-error-container: "#FFDAD6"
    background: "#131316"
    on-background: "#E4E1E6"
    surface: "#131316"
    surface-dim: "#131316"
    surface-bright: "#39393C"
    surface-container-lowest: "#0E0E11"
    surface-container-low: "#1B1B1E"
    surface-container: "#1F1F22"
    surface-container-high: "#2A2A2D"
    surface-container-highest: "#353438"
    on-surface: "#E4E1E6"
    surface-variant: "#303033"
    on-surface-variant: "#C8C5CA"
    outline: "#929094"
    outline-variant: "#353438"
    inverse-surface: "#E4E1E6"
    inverse-on-surface: "#303033"
    inverse-primary: "#B32446"
```

## Typography

A three-role typographic hierarchy: **Outfit** provides crisp, authoritative geometric headlines and panel titles; **Hanken Grotesk** delivers high-legibility body copy and verbatim CV quotes; and **Source Code Pro** anchors tabular figures, CTC bands, notice periods, and audit log timestamps.

```yaml
typography:
  display-md:
    fontFamily: "Outfit"
    fontSize: 36px
    fontWeight: 700
    lineHeight: 42px
    letterSpacing: -0.5px
  display-md-mobile:
    fontFamily: "Outfit"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Outfit"
    fontSize: 24px
    fontWeight: 600
    lineHeight: 30px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Outfit"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  headline-sm:
    fontFamily: "Outfit"
    fontSize: 15px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0px
  body-lg:
    fontFamily: "Hanken Grotesk"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 22px
    letterSpacing: 0px
  body-md:
    fontFamily: "Hanken Grotesk"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Hanken Grotesk"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Hanken Grotesk"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 18px
    letterSpacing: 0px
  label-md:
    fontFamily: "Hanken Grotesk"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 16px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "Hanken Grotesk"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 14px
    letterSpacing: 0.3px
  mono-md:
    fontFamily: "Source Code Pro"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "Source Code Pro"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

Designed for a **1440×900 desktop workspace** using a 12-column CSS Grid with an 8px base rhythm (4px micro-steps). Multi-panel workspaces avoid nested card-inside-card clutter by using a flat tonal background (`surface-container-low`) with `surface-container-lowest` (`#FFFFFF`) panels separated by 1px hairline borders.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 24px
  section: 32px
  page-margin: 20px
```

## Elevation & Depth

Hierarchy relies on **Crisp Hairline Outlines & Tonal Layering** rather than heavy drop shadows. Primary panels sit on `#FFFFFF` (`surface-container-lowest`) with `1px solid` `outline-variant` borders over a `#F6F2F7` (`surface-container-low`) workspace canvas. Interactive hover states shift border contrast or surface tone subtly without layout shift.

## Shapes

Restrained, sharp-edged professionalism: `8px` (`md`) for primary workspace panels and candidate cards, `4px` (`sm`) for inputs, buttons, and "Verify on call" flags, and `9999px` (`full`) only for compact status pills such as rank badges or the `SYNTHETIC DATA ONLY` indicator.

```yaml
rounded:
  sm: 4px
  DEFAULT: 6px
  md: 8px
  lg: 12px
  full: 9999px
```

## Motion & Micro-interaction

Motion is crisp and functional. Button presses, rank reordering, and tag toggles respond within 100ms, while the audit log drawer or modal enters smoothly over 200ms. No decorative loops or layout-animating transitions.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 200ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

- **Tone of voice:** Direct, factual, and transparent—built for recruiters verifying evidence under time pressure. Avoid marketing fluff or AI hype.
- **Capitalisation:** Sentence case for panel headers, labels, and flags (`Verify on call`, `Notice mismatch`); Title Case only for proper product/action titles (`Brief-to-Shortlist Copilot`, `Parse Brief`, `Approve and Export CSV`).
- **Action labels:** Explicit verb-object phrases (`Parse Brief`, `Search`, `Move Up`, `Move Down`, `Remove`, `Approve and Export CSV`, `View Log`).
- **Trust & safety:** Always keep synthetic data labelling and non-sending guarantees visible (`SYNTHETIC DATA ONLY`, `Writes CSV + audit log entry. Nothing is sent externally.`).

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
