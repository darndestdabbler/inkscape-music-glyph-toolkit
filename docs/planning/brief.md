# Brief — wrap-up program for `inkscape-music-glyph-toolkit`

> Written 2026-10-30 from the operator-approved wrap-up plan for the four
> chromatic-notation repositories. Session 1 imports this into
> `docs/planning/project-plan.md` (amend that file; do not create a
> `solution-plan.md`). Session 2 breaks §4 below into numbered sessions.

## 1. Objective

Finish, clean up and document this extension to the level of "reliable for
simple exploration", as the first stage of a three-tool pipeline
(this toolkit → `chromatic-notation-configurator` → `lilypond-chromatic-notation-base`),
then release it as **1.0.0** and make the repository public under CC0.

Out of scope: new glyph modes, new export formats, Inkscape packaging or a
Marketplace listing, anything that needs `inkex` redistributed.

Success: from a fresh clone, `python -m pytest` is green with no environment
variables set, the README's claims match the code, and a 1.0.0 tag exists.

## 2. Production split and handoff

One module: the repository itself. It runs inside the user's Inkscape as an
extension (`music_glyph_toolkit.inx` + `music_glyph_toolkit.py`), reaches no
database, and is handed over as those two files copied into the Inkscape user
extensions folder. The release is a source archive plus an annotated
`v1.0.0` tag: the release session runs the declared `pack`, then creates the
tag from `version.json` and pushes it to origin.

## 3. State on 2026-10-30

- Functionally complete for its scope. The Configurator's SVG importer was
  rebuilt against this toolkit's `data-*` contract, which settles the old
  "contract re-validation" phase.
- Unit suite: 117 tests, all passing (README still says 87).
- `test_integration.py` fails from a clean clone: it was moved from `tests/`
  to the root without updating `FIXTURES_INPUT`/`FIXTURES_EXPECTED` (it looks
  for `tests/fixtures/input/`, which does not exist; the SVGs are in `tests/`)
  or the path to `music_glyph_toolkit.py`; and it opens files without
  `encoding="utf-8"`, which fails on a cp1252 console.
- Tier 2 (`inkex.tester`) references were never frozen
  (`tests/fixtures/expected/` does not exist). Inkscape is installed at
  `C:/Program Files/Inkscape/bin/inkscape.exe`.
- `docs/planning/lessons-learned.md` still holds the v1 template placeholder,
  and `project-guidance.md` / `lessons-*.md` describe the retired v1
  `python -m ai_router` workflow.
- One open cross-repo item owned here: minim-specific stem anchors
  (a second stem-placemarker pair), recorded in the engine's
  `docs/planning/configurator-coordination-backlog.md` §4.

## 4. Work (sessions 3 onward)

**T1 — The integration suite runs from a clean clone.**
1. Fix `test_integration.py` path constants so fixtures resolve from the
   file's real location (move the fixture SVGs to `tests/fixtures/input/` as
   `tests/README.md` describes, or change the constants), and open every file
   with `encoding="utf-8"`.
2. Tier 2: freeze `tests/fixtures/expected/` references with the installed
   Inkscape and commit them, or make the Tier 2 class skip with a clear reason
   when `inkex` is unavailable. Add `requirements-dev.txt` (pytest).
3. Declare `test_integration.py` as a second suite in `dabbler.yaml`
   (`command:` form, `expensive: true`, `whole_at_close: true`,
   `runs_whole: true`), and reconcile the test counts in `README.md`,
   `tests/README.md` and `project-plan.md`.

**T2 — Minim stem anchors.**
1. Accept a second placemarker pair (`<rect id="stem-minim-up">`,
   `<rect id="stem-minim-down">`) treated like the regular stem rects, and
   export it as `.ly` defines; document it in the README. (Amended
   2026-10-30: rects, not `data-stem-minim-*` attributes, because the
   Configurator's importer reads stem anchors from the rects; see
   project-plan §0.4.)
2. Unit tests for presence, absence and Y-inversion.

**T3 — Documentation and guidance cleanup.** `Policy: fast`.
1. Replace the placeholder `lessons-learned.md` with real lessons harvested
   from `docs/session-sets/001-docs-reconciliation/change-log.md`, or delete
   it with `lessons-archive.md` and `project-guidance.md` if nothing durable
   remains; remove v1 `ai_router` instructions from what is kept.
2. README: add a "Status" line (1.0.0, complete for its scope), a "Known
   limitations" list (Inkscape required; text must be converted to paths;
   attributes go stale after manual edits until re-run), and a link to the
   Configurator for what the SVGs are for.

T3 also adds a root `version.json` reading `{ "version": "1.0.0" }`; the
release reads its version and tag from it.

**Packaging** — writes the `packaging:` block into `dabbler.yaml` and does
nothing else: a `pack` with no `push`, whose artifact is a source archive,
`argv: ["git", "archive", "--format=zip",
"--output={output}/inkscape-music-glyph-toolkit-1.0.0.zip", "HEAD"]`. Check it
with `dabbler packaging --rehearse`. (`release: tag` is not usable here: in
Dabbler 3.27.0 it validates the orchestration repository's own manifests and
names a `vsix-v*` tag.)

**Release 1.0.0** — `### Session N: Release 1.0.0 (release: 1.0.0)`, no steps.
A major version: this is the first release.

## 5. Constraints

- `docs/session-sets/` is kept in place as read-only history; other docs
  link into it.
- IP posture: this repo produces generic annotated SVGs and must make no
  claim about generating any named notation system (project-plan §3 Phase A).
- `inkex` is GPL v2+; publish this script standalone, never bundled with it.
