# Project Plan — inkscape-music-glyph-toolkit

> **Created:** 2026-07-04
> **Repo role:** Python Inkscape extension — the first stage of the
> three-repo chromatic-notation pipeline (shape authoring & normalization).
> **Tier recommendation:** `lightweight` (small, solo-maintained, dormant
> ~4 months with no open bugs; `verificationMode: out-of-band-or-none`
> is more than enough for the thin remaining work).
> **`requiresUAT` / `requiresE2E`:** `false` / `false` — this is a headless
> Inkscape extension with its own pytest-style unit + integration suite
> (87 + 22 tests); that suite is the verification surface, not a UAT
> checklist.

---

## 1. Vision (condensed)

This repo bridges visual vector editing (Inkscape) and code-based music
typesetting. It normalizes hand-drawn notehead/glyph SVGs into a strict,
predictable shape (MCLZ paths, semitone-scaled grid, computed stem
attachment points) and embeds `data-*` metadata that the sibling
`chromatic-notation-configurator` repo reads to assign pitches, colors, and
staff rules, ultimately producing a `.ly` config for the
`lilypond-chromatic-notation-base` engine.

This repo's job ends at "clean, well-annotated SVG." It does not know about
pitch classes, colors, or staff layout — that's the Configurator's job.

---

## 2. Current state (what works today)

Functionally complete for everything currently scoped:

- **Notehead Formatter** and **General Glyph Formatter** tabs in the
  extension UI.
- **1 semitone = 100 SVG units** coordinate grid, origin-centered on the
  notehead bounding box.
- **Strict MCLZ path normalization** — all SVG path commands (S/Q/T/A/H/V)
  converted to absolute M/C/L/Z.
- **Automatic stem anchor generation** as `<rect>` elements
  (`stem-up`/`stem-down`, standard 350-unit height), with correct Y-inversion
  in `buildAttachmentPoints`.
- **`.ly` export** with `/100` scaling and Y-axis inversion for direct
  LilyPond consumption.
- **`data-*` attribute embedding** — `data-semitone-height`,
  `data-stem-up-x/y`, `data-stem-down-x/y`, and (already implemented, despite
  stale unchecked boxes in the shared ecosystem plan doc)
  `data-lilypond-notehead` / `data-lilypond-hollow` / `data-lilypond-glyph`
  pre-baked LilyPond path data.
- **Semitone guideline layer** for visual reference while drawing.
- **87 unit tests + 22 integration tests**, all passing; support for
  noteheads without stems (semibreves/breves) already added.

There is no open bug and no unfinished feature in this repo's current
scope. The remaining work below is documentation/coordination, not new
capability, unless the Configurator's rewrite surfaces a real gap.

---

## 2a. Licensing note

**Resolved 2026-07-04:** the author confirmed public-domain intent for all
three repos. Added a `LICENSE` file (CC0 1.0 Universal) covering this
repo's own original code, plus a README note. One caveat specific to this
repo: `music_glyph_toolkit.py` imports Inkscape's `inkex` library (`import
inkex`), which is licensed **GPL v2+**. CC0-dedicating this project's own
code doesn't change `inkex`'s own license — it remains GPL v2+, obtained
separately by anyone running the extension. This is a normal dependency
situation (like any script that imports a GPL library) and needs no fix,
but it does mean: don't bundle/redistribute `inkex` or Inkscape itself
alongside this code without checking GPL v2+ compliance for that combined
distribution — publishing this script standalone (for users to drop into
their own Inkscape install, as today) avoids that question entirely.

---

## 3. Remaining work → session sets

### Phase A — Documentation reconciliation
**Goal:** this repo's local copy of `docs/CNB-PROJECT-PLAN-20260224.md` (a
shared doc mirrored across repos) still shows Phase 4 ("Inkscape Extension
Update") as unchecked, even though the code has shipped it. Stale plan docs
like this are exactly what causes confusion when re-orienting later.
- Update (or replace with a pointer/changelog note) the local copy to
  reflect Phase 4 as complete, with a short note on what shipped and when.
- Update `README.md`'s feature list / changelog if it doesn't already
  reflect the no-stem-notehead support and `data-lilypond-*` attributes.
- Confirm this repo's docs make **no** unqualified claims about generating
  Clairnote SN or Chromatic Lyre Notation output directly — this repo only
  produces generic annotated SVGs; any named-system framing belongs in the
  engine/Configurator docs, not here. See that guidance in the engine
  repo's `docs/planning/project-plan.md` §5 if this repo's docs ever
  reference those systems by name.
- **Size:** 1 short session, docs-only.
- **Depends on:** nothing.

### Phase B — SVG contract re-validation checkpoint (coordination, not code)
**Goal:** the Configurator's modular rewrite (`cnb/` in that repo) has not
yet rebuilt its SVG-import feature — that logic currently only exists in
the Configurator's frozen `legacy/` monolith. When the Configurator's
rewrite reaches that point (its own Phase 5/UI-components work), this
toolkit's SVG contract (`#notehead`/`#hollow`/`#stem-up`/`#stem-down` IDs,
the `data-*` attribute set documented in the shared plan §3.2) needs to be
re-confirmed still holds against the new import code.
- This is most likely **zero new code in this repo** — just a verification
  checkpoint. Only open a session set here if the Configurator's rewrite
  actually surfaces a gap (e.g., a `data-*` attribute it now needs that
  isn't emitted today).
- **Size:** 0–1 sessions, opened reactively.
- **Depends on:** Configurator reaching its SVG-import rebuild (see that
  repo's project plan, Phase 5).

### Deferred / explicitly out of scope
Clef/glyph support expansion (the extension's General Glyph mode already
supports non-notehead glyphs; whether the Configurator ever needs to *manage*
those glyphs is that repo's call, not a gap here) — do not open a session
set for this unless the Configurator repo's plan specifically requests new
attributes or export modes from this toolkit.

---

## 4. Cross-repo context

This repo is the **first stage** of the pipeline:

```
inkscape-music-glyph-toolkit (this repo)  →  chromatic-notation-configurator  →  lilypond-chromatic-notation-base
(SVG shape authoring & normalization)          (rule assignment, .ly export)       (rendering)
```

- **`chromatic-notation-configurator`** — the active bottleneck across the
  whole ecosystem right now, mid rewrite. Its legacy SVG-import code already
  consumes this toolkit's `data-*` contract successfully; the open question
  is only whether the *new* modular rewrite continues to honor that contract
  once it gets there (Phase B above).
- **`lilypond-chromatic-notation-base`** — no direct dependency on this
  repo; it consumes the Configurator's `.ly` output, not this repo's SVGs
  directly.

---

## 5. Recommended session-set decomposition

| Set slug (suggested) | Phase | Sessions | Tier | Depends on |
|---|---|---|---|---|
| `001-docs-reconciliation` | A | 1 | lightweight | — |
| `002-svg-contract-revalidation` | B | 0–1 (open reactively) | lightweight | Configurator's SVG-import rewrite (that repo's Phase 5) |

Only set 001 needs to be created now. Hold off on 002 until the Configurator
repo's plan signals it's rebuilding SVG import — check that repo's
`docs/planning/project-plan.md` before opening it.
