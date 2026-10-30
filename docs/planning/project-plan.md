# Project Plan — inkscape-music-glyph-toolkit

> **Created:** 2026-07-04
> **Amended:** 2026-10-30 — imports the wrap-up brief
> (`docs/planning/brief.md`): objective, production split, handoff
> artifacts, module contract and the remaining work toward 1.0.0 (§0, §3).
> **Amended:** 2026-10-30 (Session 2) — the cuts challenged and the minim
> anchor contract settled (§0.4); T1 and T2 reworded to match.
> **Repo role:** Python Inkscape extension — the first stage of the
> three-repo chromatic-notation pipeline (shape authoring & normalization).
> **`requiresUAT` / `requiresE2E`:** `false` / `false` — this is a headless
> Inkscape extension with its own pytest suites (117 unit tests in
> `test_music_glyph_toolkit.py`, plus `test_integration.py`, which does not
> yet run from a clean clone — see T1); those suites are the verification
> surface, not a UAT checklist.

---

## 0. Objective (wrap-up, 2026-10-30)

Finish, clean up and document this extension to the level of **"reliable
for simple exploration"**, as the first stage of the three-tool pipeline
(this toolkit → `chromatic-notation-configurator` →
`lilypond-chromatic-notation-base`), then release it as **1.0.0** and make
the repository public under CC0.

**Who uses it:** someone drawing notehead and glyph shapes in Inkscape who
hands the resulting SVGs to the Configurator.

**Out of scope:** new glyph modes, new export formats, Inkscape packaging or
an Inkscape Marketplace listing, and anything that needs `inkex`
redistributed.

**Success:** from a fresh clone, `python -m pytest` is green with no
environment variables set, the README's claims match the code, and an
annotated `v1.0.0` tag exists on origin.

### 0.1 Production split

One separately running part: the extension itself. It runs **inside the
user's own Inkscape** as an extension (`music_glyph_toolkit.inx` describes
the UI, `music_glyph_toolkit.py` does the work) and **reaches no database**
— there is no application/API tier split because there is no server and no
data store. Its only I/O is the open SVG document and, for the export mode,
one `.ly` file the user names.

### 0.2 Handoff artifacts

| Part | Handed over as | Standard command |
|---|---|---|
| The extension | The two files `music_glyph_toolkit.inx` and `music_glyph_toolkit.py`, copied into the Inkscape user extensions folder (README §Installation) | none — a file copy |
| The release | A source archive of `HEAD` plus an annotated `v1.0.0` tag | `git archive --format=zip --output={output}/inkscape-music-glyph-toolkit-1.0.0.zip HEAD`; the tag name and version are read from the root `version.json` (`{ "version": "1.0.0" }`) and pushed to origin |

There is no database, so there is no migration script.

### 0.3 Module, contract and cuts

**One module: the repository itself.** Most small solutions are one, and
this is one: a single Inkscape extension whose three pure pipeline functions
(path normalization, attachment-point building, `.ly` generation) are
already separated inside `music_glyph_toolkit.py` and unit-tested without
Inkscape.

- **Responsibility:** normalize a hand-drawn notehead or glyph into the
  strict shape the Configurator reads — absolute M/C/L/Z paths, 1 semitone
  = 100 units, origin-centered — and annotate it; optionally export the
  same geometry as a LilyPond `.ly` file.
- **Contract going in:** an SVG open in Inkscape, with text already
  converted to paths. Notehead mode needs exactly one path with
  `id="notehead"` (optionally `id="hollow"`); glyph mode needs at least one
  path; the semitone-height option must be a valid in-range number.
- **Guaranteed coming out:** the paths rewritten to absolute M/C/L/Z on the
  semitone grid; `data-semitone-height` on the processed paths; stem
  placemarkers as `<rect id="stem-up">` / `<rect id="stem-down">` (unless
  "Stem placemarkers" is unchecked); `data-lilypond-notehead` /
  `data-lilypond-hollow` / `data-lilypond-glyph` when "Include LilyPond path
  data" is on; a viewBox and a `full-view` `<view>`; a *Semitone Guidelines*
  layer; and, in export mode, a `.ly` file with `/100` scaling and Y
  inversion, leaving the canvas unchanged.
- **How it fails:** `inkex.AbortExtension` with a message saying what is
  wrong (no or several `notehead` paths, no paths, no bounding box, an
  invalid option value); Inkscape shows the message and the document is not
  changed. The `data-*` attributes go stale after a manual edit until the
  extension is re-run — documented, not an error.
- **Dependency direction:** this module depends only on Inkscape's `inkex`
  (GPL v2+, never bundled — §2a). The Configurator depends on this module's
  SVG contract; nothing here depends on the Configurator or the engine.
- **Why no further cut:** splitting the pure functions into a separate
  package would add a second artifact to install for no consumer that needs
  them on their own; the extension is deployed as two files by design.
- **Deferred cuts:** none. Clef/glyph *management* stays the Configurator's
  call (§3, Deferred).

### 0.4 Challenge (Session 2)

Session 2 challenged the cuts above against the code, the unit suite and
the Configurator's importer (`cnb/ui/svg-importer.js`) and session plan.

- **Should the one module exist as one? Yes.** The three pure pipeline
  functions (`parse_and_normalize`, `format_svg_d` / `format_scheme`,
  `path_extreme_points`) are already separable *inside* the file, which is
  all the unit suite needs: it imports them with `inkex` mocked. A separate
  package would be a third file to install, with no consumer — the
  Configurator reads the SVG, never this Python — and Inkscape loads an
  extension as the `.inx` + `.py` pair.
- **Is the contract provable? Partly, and the plan now says which part.**
  - *Path normalization* (absolute M/C/L/Z, every command type, arcs) and
    the *format* of `data-lilypond-*` strings: proven by the unit suite
    (`toolkit-unit`), which is the run of record.
  - *The `.ly` export* (`/100` scaling, Y inversion, stem exclusion,
    `\version` header): proven by Tier 3 of `test_integration.py`, once
    Session 3 makes it run and declares it as a suite.
  - *Effect-level output* — where attributes land, the stem rects, the
    guidelines layer, the viewBox and `full-view` — and the
    `AbortExtension` messages: no suite in the run of record proves these.
    They need a real `inkex`, which plain Python does not have, so Tier 2
    can only skip there. **Decision:** Tier 2 skips with a clear reason
    when `inkex` is unavailable, and its references are *not* frozen: a
    reference no recorded run ever compares against proves nothing, and
    freezing them needs pytest inside Inkscape's own Python. The gap is
    accepted for "reliable for simple exploration"; it is narrowed two
    ways — Session 3 unit-tests `parse_semitones` (pure, so its abort
    messages are provable with the mock), and Session 4 writes the minim
    logic as pure functions the unit suite calls, so the new contract
    does not widen the gap.
- **Does the dependency direction hide the likeliest change? It did.** The
  decision most likely to change is the `data-*` SVG contract the
  Configurator reads — the regular stem anchors already moved once, from
  `data-stem-*` attributes to `#stem-up`/`#stem-down` rects. The open
  question was how minim anchors travel. **Settled (amended by the
  operator after Session 2, 2026-10-30): as rects, like the regular
  stems.** The minim pair is user-drawn `<rect id="stem-minim-up">` /
  `<rect id="stem-minim-down">`, and the rects themselves are the
  contract: no `data-stem-minim-*` attributes. Session 2 had chosen
  attributes because the Configurator's plan named them, but the code
  points the other way: the Configurator's importer
  (`cnb/ui/svg-importer.js`, `readStemRect`) reads the regular anchors
  live from the rects (bottom-centre of up, top-centre of down) and keeps
  `data-stem-*` only as a legacy fallback, and this toolkit deletes stale
  `data-stem-*` attributes and computes its `.ly` stem points from the
  rects at export time. Attributes for minims would revive the retired
  mechanism and go stale whenever a rect is nudged. The Configurator's
  Session 6 step 4 is amended to read the minim rects. Y inversion applies
  only to the `.ly` export, which gains matching `-stem-minim-up` /
  `-stem-minim-down` defines (`/100`, Y inverted) beside the existing stem
  defines. T2 (§3) is worded to match.
- **Deferred cuts, decided.**
  - *Clef/glyph management* stays deferred: General Glyph mode already
    normalizes any glyph, and *managing* glyphs (assigning them roles) is
    the Configurator's model, which has requested nothing from this
    toolkit. Opening it here would build a contract with no reader.
  - *No skeleton session.* There is no solution or build file to write:
    the module is two files that already exist, the unit suite is already
    declared, and there is no database, so no architecture rule. Session
    3 declares the second suite (`test_integration.py`), which is the
    skeleton's remaining job.
  - *No hang limit in the suite commands.* pytest has none without a
    plugin; both suites are pure, sub-second and read only local
    fixtures, and `pytest-timeout` would be a dependency the
    run-of-record environment does not have.
  - *Test counts.* The README says 87 and `tests/README.md` says 61 while
    the suite has 117: hard-coded counts go stale every session. Session 3
    drops them and says what each tier covers instead, so Session 4's new
    tests stale nothing.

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
- **`data-*` attribute embedding** — `data-semitone-height` and
  `data-lilypond-notehead` / `data-lilypond-hollow` / `data-lilypond-glyph`
  pre-baked LilyPond path data. Stem anchors are carried by the
  `#stem-up` / `#stem-down` rects; the older `data-stem-up-x/y` and
  `data-stem-down-x/y` attributes are no longer emitted, and the extension
  strips them from a notehead processed by an earlier version.
- **Semitone guideline layer** for visual reference while drawing.
- Support for noteheads without stems (semibreves/breves).

**State on 2026-10-30:**

- Functionally complete for its scope. Phase A (docs reconciliation) shipped
  as session set `001-docs-reconciliation`. Phase B is settled: the
  Configurator's SVG importer was rebuilt against this toolkit's `data-*`
  contract, so no re-validation session is needed.
- **Unit suite:** 117 tests in `test_music_glyph_toolkit.py`, all passing,
  declared in `dabbler.yaml` as `toolkit-unit` (the README still says 87).
- **Integration suite fails from a clean clone:** `test_integration.py`
  moved from `tests/` to the root without updating
  `FIXTURES_INPUT`/`FIXTURES_EXPECTED` (it looks for
  `tests/fixtures/input/`, which does not exist; the SVGs sit in `tests/`)
  or its path to `music_glyph_toolkit.py`, and it opens files without
  `encoding="utf-8"`, which fails on a cp1252 console.
- **Tier 2** (`inkex.tester`) references were never frozen —
  `tests/fixtures/expected/` does not exist. Inkscape is installed on the
  maintainer's machine at `C:/Program Files/Inkscape/bin/inkscape.exe`.
- `docs/planning/lessons-learned.md` still holds the v1 template
  placeholder, and `project-guidance.md` / `lessons-*.md` describe the
  retired v1 `python -m ai_router` workflow.
- **One open cross-repo item owned here:** minim-specific stem anchors
  (a second stem-placemarker pair), recorded in the engine's
  `docs/planning/configurator-coordination-backlog.md` §4.

There is no open bug in the extension's behaviour. The remaining work (§3)
is the test harness, one small contract addition, documentation, and the
1.0.0 release.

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

## 3. Remaining work → sessions

### Done — Phase A (documentation reconciliation)
Shipped as session set `001-docs-reconciliation` (kept read-only under
`docs/session-sets/`): the local `CNB-PROJECT-PLAN-20260224.md` shows Phase 4
complete, the README reflects stemless noteheads and `data-lilypond-*`, and
the docs make no claim about generating any named notation system.

### Settled — Phase B (SVG contract re-validation)
The Configurator's SVG importer has been rebuilt against this toolkit's
`data-*` contract, so the reactive checkpoint is closed with no session.

### T1 — The integration suite runs from a clean clone
1. Fix the path constants in `test_integration.py` so fixtures and
   `music_glyph_toolkit.py` resolve from the file's real location — either
   move the fixture SVGs to `tests/fixtures/input/` as `tests/README.md`
   describes, or change the constants — and open every file with
   `encoding="utf-8"`.
2. Tier 2: freeze `tests/fixtures/expected/` references with the installed
   Inkscape and commit them, or make the Tier 2 class skip with a clear
   reason when `inkex` is unavailable. Add `requirements-dev.txt` (pytest).
3. Declare `test_integration.py` as a second suite in `dabbler.yaml`
   (`command:` form, `expensive: true`, `whole_at_close: true`,
   `runs_whole: true`), and drop the hard-coded test counts from
   `README.md` and `tests/README.md` in favour of what each tier covers
   (§0.4).

**Key deliverable:** `python -m pytest` green from a fresh clone with no
environment variables set.

### T2 — Minim stem anchors
1. When the user has drawn a second placemarker pair
   (`<rect id="stem-minim-up">`, `<rect id="stem-minim-down">`), "Update
   SVG Canvas" keeps both rects in place as placemarkers, treated like
   `stem-up`/`stem-down` (never normalized as geometry, never exported as
   paths); with only one it aborts naming the missing one. No `data-*`
   attribute is written for them. Export validation accepts the two rects,
   and the `.ly` export adds `-stem-minim-up` / `-stem-minim-down` defines
   (bottom-centre of the up rect, top-centre of the down rect, `/100`, Y
   inverted). The point and define computations are pure functions.
2. Unit tests for presence, absence, a half pair and Y inversion; the
   README's contract section and workflow document the pair.

**Key deliverable:** the open cross-repo item in the engine's
`configurator-coordination-backlog.md` §4 is answered, as rects the
Configurator's importer reads the same way it reads the regular stems
(§0.4).

### T3 — Documentation and guidance cleanup (`Policy: fast`)
1. Replace the placeholder `lessons-learned.md` with real lessons harvested
   from `docs/session-sets/001-docs-reconciliation/change-log.md`, or delete
   it with `lessons-archive.md` and `project-guidance.md` if nothing durable
   remains; remove the v1 `ai_router` instructions from whatever is kept.
2. README: add a "Status" line (1.0.0, complete for its scope), a "Known
   limitations" list (Inkscape required; text must be converted to paths;
   attributes go stale after manual edits until re-run), and a link to the
   Configurator for what the SVGs are for.
3. Add a root `version.json` reading `{ "version": "1.0.0" }`; the release
   reads its version and tag from it.

**Key deliverable:** the README's claims match the code; no retired v1
workflow instructions remain.

### Packaging
A session that writes the `packaging:` block into `dabbler.yaml` and does
nothing else: a `pack` with no `push`, whose artifact is the source archive,
`argv: ["git", "archive", "--format=zip",
"--output={output}/inkscape-music-glyph-toolkit-1.0.0.zip", "HEAD"]`. Its
check is `dabbler packaging --rehearse`. (`release: tag` is not usable here:
in Dabbler 3.27.0 it validates the orchestration repository's own manifests
and names a `vsix-v*` tag.)

### Release 1.0.0
`### Session N: Release 1.0.0 (release: 1.0.0)`, with no steps. The
framework runs the declared `pack`, then creates the annotated `v1.0.0` tag
from `version.json` and pushes it to origin. **Proposed version: 1.0.0 —
major**, as the first release; for the operator to approve with the plan.

### Constraints
- `docs/session-sets/` stays in place as read-only history; other docs link
  into it.
- IP posture: this repo produces generic annotated SVGs and makes no claim
  about generating any named notation system (Phase A).
- `inkex` is GPL v2+: publish this script standalone, never bundled with it
  (§2a).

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

- **`chromatic-notation-configurator`** — consumes this toolkit's SVGs. Its
  rebuilt SVG importer reads this toolkit's `data-*` contract, which settled
  Phase B. The one open item between the two is the minim stem anchors (T2).
- **`lilypond-chromatic-notation-base`** — no direct dependency on this
  repo; it consumes the Configurator's `.ly` output, not this repo's SVGs
  directly.

---

## 5. Work areas toward 1.0.0

Session 2 of `docs/sessions/session-plan.md` breaks these into numbered
sessions (sessions 3 onward); this table is their order and scope, not the
session list.

| Area | Scope | Sessions (estimate) | Depends on |
|---|---|---|---|
| T1 — integration suite from a clean clone | tests, fixtures, `dabbler.yaml` suite, counts | 1–2 | — |
| T2 — minim stem anchors | extension + unit tests + README table | 1 | T1 (so the integration suite proves it) |
| T3 — docs and guidance cleanup, `version.json` | docs only (`Policy: fast`) | 1 | T2 (README documents the final contract) |
| Packaging | `packaging:` block only | 1 | T3 (`version.json` exists) |
| Release 1.0.0 | no steps | 1 | Packaging |

Phase A's session set `001-docs-reconciliation` is complete; Phase B needs
no session.
