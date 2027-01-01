# Session plan

> **Purpose:** the numbered sessions this repository runs, in order. The
> first two set the project up; everything after them is the work.
> **Workflow:** Full

---

## Sessions

### Session 1: Author or import the solution plan

1. Register.
2. The brief is the prompt this session was started with, or
   `docs/planning/brief.md`: what the solution is — its purpose, who uses
   it, what it must do and what is out of scope, what success looks like,
   and whether a plan or notes already exist. With neither, ask the person
   who started the session for it and write their answer to that path
   before any work. The plan's substance is theirs: do not search
   neighbouring directories for one, and do not draft one from the folder
   name. Before any module is proposed, ask them how production is split:
   what runs separately in production, and which part may talk to the
   database? Offer the default -- an application tier that calls an API
   tier, and only the API tier talks to the database. Then create — or
   import — `docs/planning/solution-plan.md`: the
   objective a reader can act on; the *Production split* they answered;
   the *Handoff artifacts*, what each separately running part is handed
   over as, with the standard command for its form -- for .NET an IIS site
   package (`dotnet publish`) or a Windows Service (a Worker Service
   published for a service host), for Java a runnable jar or a war (`mvn
   package` writing into `{output}`, which `packaging.pack` requires --
   say through a property the POM's jar or war plugin takes as its
   output directory, `-Dhandoff.dir={output}`) or an image (Spring
   Boot's `build-image`), for the database a
   SQL migration script (`dotnet ef migrations script --idempotent`); the
   real form is produced later, and a tutorial produces the easiest one to
   test; the modules, with what each is
   responsible for, the contract each exposes (what must be true going
   in, what is guaranteed coming out, how it fails), the dependency
   direction, the reason for each cut and the cuts deferred — one module
   is a fine answer, and most small solutions are one; and the phases or
   feature areas with their key deliverables, each scoped to a handful of
   focused AI sessions. A repository that already has
   `docs/planning/project-plan.md` amends that file instead.
3. Where the plan has several modules, say in it how each is a project:
   a `.csproj` listed in the root solution file for .NET, or a Maven module
   listed in the parent `pom.xml`, each reaching a sibling by project
   reference -- a `<ProjectReference>`, or a dependency at
   `${project.version}`. The first numbered session, the skeleton, writes
   the projects.

The framework then verifies the work cross-provider, runs the suites as
the run of record and closes the session. These are the framework's,
not steps to plan.

This session writes the plan and nothing else: it creates, edits or
deletes no code, project, build file, test, `dabbler.yaml` suite or
packaging.

**Creates:** `docs/planning/solution-plan.md`. A later revision is just
another plan session that amends the same file.

### Session 2: Challenge the plan, then break it into numbered sessions

1. Register.
2. Read `docs/planning/solution-plan.md` (or `docs/planning/project-plan.md`
   where that is the file this repository keeps its plan in) and challenge
   its cuts: for each
   module, whether it should exist, whether its contract is a promise
   something can prove, and whether the dependency direction hides the
   decisions most likely to change; decide each deferred cut or say why it
   stays deferred. Record the answers in the plan's rationale.
3. Break the plan into numbered sessions appended to this file. Each
   session is a focused unit of
   work one AI coding session can complete: one
   `### Session <N>: <title>` heading, and its steps as a top-level
   ordered list. Step 1 registers the session and the rest are the
   work: cross-provider verification, the run of record and the close
   are the framework's, never steps to plan. Never
   write a step that says "run the tests" without saying which run it
   means. Order sessions so earlier ones unblock later ones — a module
   before the modules that depend on it — and keep at most ~3 work steps
   per session.

   The first numbered session is the skeleton. For .NET it writes the
   solution file and every project the plan names, with their
   references; for Maven or Gradle, the parent build and every module.
   Either way it declares the test suite in `dabbler.yaml` under
   `testing.suites`, even before any tests exist, with `expensive: true`
   where its run is the run of record and a hang limit in its command --
   `dotnet test --blame-hang-timeout 5m`, or Surefire's
   `forkedProcessTimeoutInSeconds` -- so every later run inherits it,
   and adds the architecture test the plan requires -- where only the
   API tier may reach the database, that rule. Later sessions fill the
   modules in and never re-create what the skeleton made.

   Packaging and releases are sessions of their own. Where the plan
   names *Handoff artifacts*, plan one packaging session -- early, with
   project files only, or later -- that writes the `packaging:` block in
   `dabbler.yaml` and does nothing else; its check is `dabbler packaging
   --rehearse`, which runs the pack and pushes nothing. A release is a
   session with no steps, headed `### Session <N>: Release <version> (release:
   <version>)`; propose its version -- patch, minor or major by what the
   sessions it releases change -- for the person to approve with the plan.

The framework then verifies the work cross-provider, runs the suites as
the run of record and closes the session. These are the framework's,
not steps to plan.

This session writes the plan and nothing else: it creates, edits or
deletes no code, project, build file, test, `dabbler.yaml` suite or
packaging.

**Creates:** the numbered session list the rest of this repository runs,
starting with the skeleton session.

> Do NOT hand-author `sessions.json`. The first `session start`
> bootstraps it from this plan — state files are the writers' job.

### Session 3: The integration suite runs from a clean clone

**Why.** `test_integration.py` moved from `tests/` to the root without its
paths: it looks for `tests/fixtures/input/` (the SVGs sit in `tests/`) and
puts the repository's *parent* on `sys.path`, and it opens files without
`encoding="utf-8"`, so it fails on a cp1252 console. It is also the only
suite that proves the `.ly` export (project plan §0.4). This session stands
in for the skeleton: there are no projects to write, and it declares the
second suite.

1. Register.
2. In `test_integration.py`, point `FIXTURES_INPUT` at `tests/` (the
   fixtures stay where they are) and `sys.path` at the file's own
   directory, fix every other path built from `TEST_DIR` and `".."` (the
   source-file reads near lines 259, 269 and 437 still point at the
   repository's parent), and open every file with `encoding="utf-8"`.
   Tier 2 skips with a stated reason when `inkex` is not importable **or**
   its expected references are missing: `inkex` is on PyPI (1.4.1), so a
   machine that installs it must not run comparisons against references
   that were never frozen (§0.4). The module docstring says so. Add
   `requirements-dev.txt` naming `pytest`.
3. Add tests for `parse_semitones` to `test_music_glyph_toolkit.py`: a
   valid value, a non-numeric value and an out-of-range value, the last two
   raising with their messages.
4. Declare `test_integration.py` in `dabbler.yaml` as a second suite,
   `toolkit-integration` (`command: python -m pytest -q test_integration.py`
   — without `-X utf8`, so the run of record proves the encoding fix —
   `expensive: true`, `whole_at_close: true`, `runs_whole: true`), and
   replace the comment that says it is not declared. Correct
   `tests/README.md` to the real layout and commands, and drop the
   hard-coded test counts there and in `README.md` in favour of what each
   tier covers.

**Non-goals.** Freezing Tier 2 references. Any change to
`music_glyph_toolkit.py`.

**Tests.** The run of record runs both suites, `toolkit-unit` and
`toolkit-integration`, whole; `python -m pytest` from the repository root
with no environment variables set is green, Tier 2 reported as skipped.

### Session 4: Minim stem anchors

**Why.** The one open cross-repo item owned here (the engine's
`configurator-coordination-backlog.md` §4): the SVG contract has one stem
placemarker pair, so minim anchors cannot differ from crotchet anchors. The
minim pair travels the way the regular pair does, as rects the
Configurator's importer reads (project plan §0.4, amended after Session 2):
no `data-stem-minim-*` attributes.

1. Register.
2. In `music_glyph_toolkit.py`: treat `<rect id="stem-minim-up">` and
   `<rect id="stem-minim-down">` as placemarkers like `stem-up`/`stem-down`
   (add them where `STEM_IDS` is consulted, so "Update SVG Canvas" keeps
   them in place, never normalizes them as geometry and never exports them
   as paths, while still counting them in the full-view bounds); with only
   one of the pair present, abort naming the missing one. Export validation
   accepts the pair, and the `.ly` export adds `-stem-minim-up` /
   `-stem-minim-down` defines beside the existing stem defines
   (bottom-centre of the up rect, top-centre of the down rect, `/100`, Y
   inverted). The attachment points and the define lines come from pure
   functions.
3. In `test_music_glyph_toolkit.py`, tests named after those functions for
   presence, absence, a half pair and Y inversion.
4. README: the minim pair in the contract section (rect ids and how the
   point is taken from each), and a workflow step for drawing the pair
   after the first "Update SVG Canvas".

**Non-goals.** Generating the minim rects automatically. Any change in the
Configurator, which reads the attributes in its own Session 6.

**Tests.** The run of record runs `toolkit-unit` and
`toolkit-integration` whole; the new tests are in `toolkit-unit`.

### Session 5: Documentation and guidance cleanup

Policy: fast

**Why.** `docs/planning/lessons-learned.md` still holds the v1 template
placeholder, `project-guidance.md` and `lessons-*.md` describe the retired
v1 `python -m ai_router` workflow, and the README has no status line or
list of known limitations.

1. Register.
2. Replace the placeholder `lessons-learned.md` with real lessons
   harvested from `docs/session-sets/001-docs-reconciliation/change-log.md`,
   or delete it with `lessons-archive.md` and `project-guidance.md` if
   nothing durable remains; remove the v1 `ai_router` instructions from
   whatever is kept, and fix any link to a deleted file.
   `docs/session-sets/` stays as read-only history.
3. README: a "Status" line (1.0.0, complete for its scope), a "Known
   limitations" list (Inkscape required; text must be converted to paths;
   attributes go stale after manual edits until re-run; Tier 2 tests need
   Inkscape's Python), and a link to the Configurator for what the SVGs are
   for. No claim about generating any named notation system.
4. Add a root `version.json` reading `{ "version": "1.0.0" }`.

**Non-goals.** Any change to `music_glyph_toolkit.py` or the tests.

**Tests.** The run of record runs `toolkit-unit` and
`toolkit-integration` whole; this session changes neither.

### Session 6: Packaging

1. Register.
2. Replace the commented example in `dabbler.yaml` with a `packaging:`
   block holding a `pack` and no `push`: `argv: ["git", "archive",
   "--format=zip",
   "--output={output}/inkscape-music-glyph-toolkit-1.0.0.zip", "HEAD"]`.
   Its check is `dabbler packaging --rehearse`, which runs the pack and
   pushes nothing.

**Non-goals.** Anything else: this session writes the `packaging:` block
only.

### Session 7: Release 1.0.0 (release: 1.0.0)

No steps: the framework runs the declared `pack`, then creates the
annotated `v1.0.0` tag read from `version.json` and pushes it to origin.
**Proposed version: 1.0.0 — major**, the first release, for the operator
to approve with this plan.

### Session 8: Update never destroys or resets the user's drawing

**Why.** A whole-repository audit on 2026-11-02
(`docs/planning/audit-2026-11-02.md`; finding IDs below refer to it)
found that 1.0.0's Update can delete the drawing it is meant to normalise
(H1), throws away stem positions the user set by hand (M2, M3), and leaves
the other mode's data behind when a file switches modes (M7). None of the
suites noticed, because no test runs the extension class (M10).

1. Register.
2. H1: when the current layer is the guidelines layer, or the notehead is
   inside it, Update must neither clear nor recreate shapes there. It works
   on the notehead's own layer and rebuilds only the guidelines layer's
   generated content. M7: a mode switch removes the other mode's `data-*`
   attributes and stem rects. Prove each by a test that runs
   `MusicGlyphToolkit` itself on an SVG fixture, using `inkex` from PyPI
   (add `inkex` to `requirements-dev.txt`). Do not test a copy of the
   logic. Run the toolkit-unit suite.
3. M2, M3: a re-run keeps stem and minim rects where the user put them,
   relative to the notehead. When the notehead is rescaled, all four rects
   move and scale with it. The README's "re-run after edits" advice must
   then be true. Prove it the same way: run the extension twice, with a
   hand-moved stem between the runs.

### Session 9: Honour transforms and parse every path

1. Register.
2. H2, M8: before measuring or normalising, apply the composed transform
   (ancestor groups and layers, then the element's own) to paths and stem
   rects, including Inkscape's flipped rects (`scale(-1,1)` with negated
   x). Bake the result in so the output carries no transform. In the
   README's SVG contract, state that the output never has a transform, so
   the Configurator's importer can rely on it. Tests run the extension on
   a rotated group, a flipped group, a translated legacy layer and a
   flipped stem rect.
3. L2: parse compact arc flags (`a1 1 0 0110 10`) correctly or fail
   loudly; never drop an arc silently. L4: a stem drawn as a `<path>`
   aborts with a message saying to draw it as a rectangle. L3: make the
   strict MCLZ checkbox take effect or remove it from the `.inx` and the
   README. Add a unit test for each.

### Session 10: Tests that can fail

1. Register.
2. M9: make Tier 2 real.
   - Its classes subclass `inkex.tester.TestCase` with `ComparisonMixin`.
   - References live where inkex looks for them, or the location is
     configured explicitly.
   - Freeze the references with inkex from PyPI, so they need no Inkscape
     install.
   - Document the real command that regenerates them, and remove the
     `--create-references` claim unless it is implemented.
   - Tier 2 skips only when `inkex` is not installed, which the dev
     requirements now prevent.

   Prove it by running the toolkit-integration suite: Tier 2 runs and
   passes, and corrupting one reference makes it fail.
3. M10: replace the vacuous Tier 3 checks.
   - `"1.0" in scheme` becomes an exact parse.
   - The embed-order check must be able to fail.
   - The stem-define tests run the real export.
   - Tests that grep the source run the code instead.

   Check this the way the audit did: re-apply the audit's six mutants
   (stem anchors, rect placement, the data attribute wrapper, minim bounds,
   stale cleanup, Y inversion) by hand. Each must make a suite fail. Revert
   them, and record the result in the session notes.

### Session 11: Export that compiles, documentation that is true

1. Register.
2. M1: correct the README's `make-path-stencil` example and the `.ly`
   header comment. LilyPond 2.24 and 2.26 take `(make-path-stencil path
   thickness x-scale y-scale fill)`. Add a test that compiles the
   README example with LilyPond when it is on `PATH`, and skips with a
   reason otherwise. M4: a non-ASCII document name exports correctly (write
   the file as UTF-8), and a failed export leaves no empty file behind.
   L1: strip control characters and newlines from the document name before
   it goes into the header comment.
3. L5, L6, L7: fix the macOS user-extensions path for Inkscape 1.x, and
   call coordinates "semitone units (÷100)" wherever they are called
   staff-space units. State in the README that a consumer converts
   semitones to staff spaces by dividing by its staff's semitones per
   staff space, as the Configurator does from 1.0.1. Make the bundled LY
   spec §7 agree with the code.
4. Release archive hygiene: add `.gitattributes` `export-ignore` for
   `.vscode/`, `AGENTS.md`, `CLAUDE.md`, `docs/sessions/`,
   `docs/transcripts/` and `docs/planning/`, so that
   `dabbler packaging --rehearse` produces a zip holding only what a user
   installs or reads. List the zip in the session notes. Set
   `version.json` to `1.0.1`, and add `CHANGELOG.md` entries for 1.0.0
   and 1.0.1.

### Session 12: Release 1.0.1 (release: 1.0.1)

### Session 13: Installation a newcomer can follow, and a dialog that says its version

**Why.** On 2026-11-05 the operator's own Inkscape was still running the
February build of the toolkit: the two files had been copied once and
never replaced, and nothing in the dialog said which version was loaded.
The README's "Installation" says where the files go but not where to get
them, how to tell that the new copy is the one running, or how to
update. The umbrella's guide (its U1 install page) links this README
rather than copying it, so this is the one place the instructions must
be complete.

1. Register.
2. Rewrite README "Installation" as two sections a person who has never
   opened an extensions folder can follow:
   - **Install.** Where the two files come from: the release zip on the
     GitHub Releases page (`music_glyph_toolkit.inx` and
     `music_glyph_toolkit.py` at its root) or the same two files from the
     repository root. The user extensions folder per platform, with the
     Windows note that `%APPDATA%` is typed into the Explorer address bar,
     that the `extensions` folder may need creating, and that a Microsoft
     Store Inkscape keeps its folder elsewhere, so **Edit → Preferences →
     System → User extensions** is the authority on every platform (its
     *Open* button opens the folder). No Python or pip: Inkscape's own
     Python and `inkex` run the extension. Restart Inkscape, which reads
     extensions only at startup. Verify: *Extensions → Music Typography →
     Music Glyph Toolkit…* exists and the first line of its dialog shows
     the version (step 3).
   - **Update.** Replace both files, restart Inkscape, check the version
     line. State the symptom of a stale copy: the menu entry is there but
     the dialog lacks a control the CHANGELOG names, or shows an older
     version.
3. Show the version in the dialog: a `<label>` as the first element of
   the `.inx` reading `Music Glyph Toolkit <version>`, taken from
   `version.json` at release time. Add a unit test that the label's
   version equals `version.json` so a release cannot ship a stale label.
   Mention the label in the README's verify step and in `CHANGELOG.md`
   under 1.0.2; set `version.json` to `1.0.2`.

### Session 14: Release 1.0.2 (release: 1.0.2)

### Session 15: One action, or the right one inferred

**Why.** On 2026-11-13, drawing the Configurator tutorial's diamond
notehead (Configurator session 67), the operator ran the Notehead
Formatter with **Action: Export to LilyPond (.ly)** on a file the
toolkit had never formatted. The export only validates, so it refused
with "Export validation failed … contains forbidden commands: l, m …
Run the Notehead or Glyph formatter first". The file had a `notehead`
path, a `hollow` path and no stems: plainly a drawing waiting for
*Update SVG Canvas*. The message's "run the formatter first" does not
say that the formatter is the other entry of the Action menu, and a
newcomer reads it as a fault with relative path commands. The operator
asks why there are two actions at all, since Update is meant to be
idempotent (session 8: re-running never resets the drawing; the notehead
is re-centred and re-scaled only when it is not already), and whether
the General Glyph Formatter should be its own menu entry.

1. Register.
2. **Explore, and write the answer down first** (a short design note in
   `docs/planning/`, for the operator to approve before code changes):
   - Is Update idempotent in every case the tests know (notehead with and
     without hollow, stems moved by hand, minim stems, glyph mode,
     guidelines on and off)? A test that runs Update twice and compares
     the documents byte for byte settles it; any difference found is a
     bug fixed in this session.
   - **One action:** Update the canvas and, when asked, also write the
     `.ly` (a tick box, "Also export to LilyPond", with the output path),
     against keeping two actions. What the export's promise "your SVG
     canvas was left unchanged" becomes.
   - **Inference**, if two actions stay: export on a file that has a
     `notehead` path (and optionally `hollow`) but is not formatted (no
     `data-semitone-height`, relative or arc commands, not centred, no
     stem rects) either formats it first or stops with a message that
     names the fix: "Set Action to Update SVG Canvas, Apply, then export."
     At the least, every "run the formatter first" message names the
     Action menu entry.
   - **Two menu entries:** Notehead Formatter and General Glyph Formatter
     as separate entries under Extensions › Music Typography (two `.inx`
     files sharing `music_glyph_toolkit.py`), each dialog showing only its
     own settings, against the one dialog with tabs. What session 13's
     install and update instructions then name.
3. Implement what the operator approves, with tests: the integration
   suite runs the dialog's combinations on an unformatted file (the
   tutorial's diamond as Inkscape saves it, relative commands and a layer
   transform) and on a formatted one.
4. README and `CHANGELOG.md`; the version (proposed 1.1.0 if the dialog
   or menu changes, 1.0.3 if only the messages do) set for session 16:
   `version.json`, and session 16's heading and `(release: x.y.z)`
   marker in this plan amended to match if it is not 1.1.0.
   Tell the Configurator what changed, so its tutorial (Configurator
   session 68) names the dialog as it is.
5. **The release zip reaches the Releases page.** Session 13's README
   tells a newcomer to download the release zip from the GitHub Releases
   page, but on 2026-12-22 the repository had no releases. `packaging:`
   in `dabbler.yaml` declares a `pack` and no `push`, so a release session
   builds the zip and uploads it nowhere, and the 1.0.2 release
   (session 14) shipped a zip still named `…-1.0.1.zip`.
   - `pack`: name the zip from `{version}`
     (`--output={output}/inkscape-music-glyph-toolkit-{version}.zip`), so
     the version is set once, in `version.json`.
   - `push`: create the GitHub Release for the version's tag with the zip
     attached. The router requires `{artifact}` and `{feed}` in its argv,
     and `{secret}` naming a credential env var when the feed takes one;
     the credential is named, never held. Choose the command (for example
     `gh release create`, or the REST upload) by what can take the token
     through argv, and say why in the step's notes.
   - Check: `dabbler packaging --dry-run` (the block loads) and
     `dabbler packaging --rehearse` (the pack makes the right-named zip).
   - 1.0.2 gets no GitHub Release retroactively, because only a release
     session publishes. Session 16 is the first release whose zip is on
     the page. Until then the README's other option, the two files from
     the repository root, still works; check that the Install section
     says so plainly.

### Session 16: Release 1.1.0 (release: 1.1.0)

No steps: the framework runs the declared `pack` and `push`. The pack
zips HEAD as `inkscape-music-glyph-toolkit-1.1.0.zip`, named from
`version.json`. The push runs `tools/github_release.py`, which creates
the GitHub Release `v1.1.0` for HEAD (GitHub makes the tag) and uploads
the zip to it, so the zip lands on the Releases page. With a `push`
declared, the router makes no annotated tag of its own.

**Before it starts:** set `DABBLER_GITHUB_TOKEN` in the environment the
session runs in. It is a token with `contents:write` on the repository.
Without it, the publish refuses before it packs anything.

**Version: 1.1.0 — minor.** Session 15 changed the dialog and the menu
(two menu entries, one action) and set `version.json` to 1.1.0.

### Session 17: Side stems and middle stems, named

**Why.** The operator's consultation of 2026-12-21 and 2026-12-22 (in
the Trainer, its session 134, with Sol's and Argon's advice) settled that
a stem's place, in the middle of the notehead or at its side, is a
choice within a notation and not a notation of its own. So one notehead
file carries both places, and the toolkit names the stems it places:
`stem-up-side`, `stem-down-side`, `stem-up-middle`, `stem-down-middle`.
It warns, renaming nothing, when a name and a stem's position disagree.
Today the toolkit knows one pair, `stem-up` and `stem-down`, which it
places at the side; the operator drew each new head twice, once with
that pair dragged to the middle (`D:\notehead-configs`,
`…-StemMiddle.svg` and `…-StemSide.svg`). The Configurator reads the four
names from its session 104 and needs the toolkit's files, each head with
its four named stems, before its session 107; the engine's 1.13.0 and
the Trainer's session 134 follow. Release version proposed: **1.2.0**,
a minor version: ids and dialog controls are added, and a file
formatted before, with its unnamed pair, formats as it did. No release:
session 18 publishes.

What the Configurator's importer does with a file (its session 104),
which this session's output must suit: it reads the four named rects by
the rule it reads `stem-up` and `stem-down` by (the bottom-centre of an
up rect, the top-centre of a down rect), into a side set and a middle
set; a file with one named pair gives that set alone; a file with
`stem-up` and `stem-down` imports as before, with no place; **a named
pair with one rect missing, and a file with both named and unnamed
stems, are refused**; and `stem-minim-up` and `stem-minim-down` belong
to the unnamed pair only.

1. Register.
2. **A short design note first** (`docs/planning/`, for the operator to
   approve before code changes), settling what this plan proposes and
   leaves open, each with a drawing of the oval, the kite, the heart and
   the parallelogram from `D:\notehead-configs`:
   - **Where a middle stem is placed.** Proposed: centred on x = 0, the
     up stem's bottom on the highest point where the vertical through
     the notehead's centre crosses its outline, the down stem's top on
     the lowest, found from the curves themselves as the side stems'
     extremes are; where the vertical does not cross the outline, the
     box's top and bottom. The operator's hand-placed middles are near
     this on the oval (1.4533 semitones up on a head 3.19 tall), in the
     heart's cleft (1.005) and on the parallelogram's edge (2.0), and
     inside it on the kite (1.6667 of 2); the note says how far the
     proposal is from each. Side stems stay where the toolkit puts
     `stem-up` and `stem-down` today.
   - **The dialog.** Proposed: **Stem placemarkers** stays, off for a
     stemless notehead; under it **Stems to place**: *Side and middle*
     (the default), *Side only*, *Middle only*, and *One unnamed pair
     (stem-up, stem-down)*, which is the toolkit before 1.2.0. And
     **This file's stem-up and stem-down are**: *Stop and ask* (the
     default), *Side stems*, *Middle stems*.
   - **The colours.** Proposed: the two colour fields stay, up and down,
     for both places.
   - **When a name and a position disagree.** Proposed: a stem named
     for the side whose centre is nearer the notehead's centre line than
     the edge on its side, or one named for the middle whose centre is
     nearer an edge than the centre line, draws a message naming the
     rect and both readings; the canvas is formatted all the same, and
     nothing is renamed or moved.
3. **The four names** (`music_glyph_toolkit.py`). `STEM_IDS` and
   everything that reads it take the four: baking transforms, moving
   the rects with a re-centred or re-scaled notehead, the rect-only
   rule, the guidelines' and the full view's bounds, the path export's
   exclusions, the General Glyph Formatter's clean-up. Every stem is
   gathered into the notehead's layer behind the notehead and the
   hollow.
4. **Placing** (the Notehead Formatter). With placemarkers on, each
   stem of the places chosen that the file lacks is generated, named,
   at its place; a stem the file has is kept where it is, as today. A
   stem of a place not chosen is left alone when its pair is whole.
   Placemarkers off removes every stem, named or not.
5. **What stops the run**, each with a message that names the rect and
   the fix, and nothing changed on the canvas:
   - a named pair with one rect missing whose place is not among those
     to place;
   - `stem-up` or `stem-down` in the file with a named place chosen and
     **This file's stem-up and stem-down are** left at *Stop and ask*:
     the message names that control and the unnamed choice;
   - named stems in the file with *One unnamed pair* chosen;
   - `stem-minim-up` or `stem-minim-down` in a file whose stems are, or
     are about to be, named: the minim pair goes with the unnamed pair
     only, and the message says to delete it or choose the unnamed pair.
6. **Renaming, when asked.** With **This file's stem-up and stem-down
   are** set to *Side stems* or *Middle stems*, the unnamed pair takes
   that place's names, each rect where it is, before the missing stems
   are generated. This is how a file from before 1.2.0 becomes a file
   with four: open the operator's `Oval-30-SplitHollow-StemMiddle.svg`,
   choose *Middle stems*, Apply, and it has its hand-placed middle pair
   and a generated side pair. The disagreement message of step 2 runs
   after the rename, so the wrong choice is said.
7. **The `.ly` export** writes one define for each stem rect in the
   file, named from its id as today (`<file>-notehead-stem-up-side` and
   the three others; `-stem-up` and `-stem-down` and the minim pair for
   an unnamed file), in the order side up, side down, middle up, middle
   down.
8. **Applying again changes nothing**, for every choice of step 2's
   controls, byte for byte, as session 15 holds it for the unnamed pair.
9. **README** (the features, the workflow's steps, the export's
   comment block, the SVG Contract's table with the four ids and which
   the tool draws), `tests/README.md`, the two `.inx` files (the
   controls, the workflow labels, the version line), and
   `CHANGELOG.md` under 1.2.0, which says: the four names and the two
   controls; that **the Configurator reads the named stems from 1.5.0,
   and until it is released *One unnamed pair* writes the file every
   Configurator reads**; and how to turn a file from before 1.2.0 into
   one with four. `version.json` says 1.2.0. Tell the Configurator what
   the files hold, so its session 104's importer and its README name
   the dialog as it is.

**Non-goals.** No change to how a path, a hollow or a glyph is
formatted. No place read from a stem's position: the names say it, and
the position only draws the message. No minim pair for a named place.
No stem moved or renamed without being asked. No change to the
Configurator, the engine or the Trainer. The operator's files in
`D:\notehead-configs` are not rewritten by the session; two are copied
into `tests/` as fixtures.

**Tests.** `test_music_glyph_toolkit.py` (suite `toolkit-unit`): the
crossing of the centre line with an outline, on a curve, a straight
edge, the heart's cleft and an outline the line misses; the reading of
a stem's place from its position, at the boundary; each stop of step 5
and its message; the rename. `test_integration.py` (suite
`toolkit-integration`): each choice of **Stems to place** on an
unformatted notehead (`tests/diamond_unformatted.svg`) and on a
formatted one, with new references in `tests/refs/`; the rename on a
copy of the operator's `Oval-30-SplitHollow-StemMiddle.svg` and of
`Heart-Left-StemMiddle.svg`, the hand-placed pair unmoved to the last
digit; a stem dragged across the notehead, the message and the file
otherwise unchanged; two Applies byte for byte for each; the `.ly`'s
defines; the existing references for `--stem_names unnamed` (or the
argument's name as built) byte for byte as they are today, so a file
from before 1.2.0 formats as it did; the dialog's version line equal to
`version.json`. Suite `release-script`, whole, untouched.

### Session 18: Release 1.2.0 (release: 1.2.0)

No steps: the framework runs the declared `pack` and `push`, as in
session 16. The pack zips HEAD as
`inkscape-music-glyph-toolkit-1.2.0.zip`, named from `version.json`,
and the push creates the GitHub Release `v1.2.0` with the zip on it.

**Before it starts:** set `DABBLER_GITHUB_TOKEN` in the environment the
session runs in, as for session 16.

**Version: 1.2.0 — minor.** Session 17 adds the four stem names and two
dialog controls, and sets `version.json` to 1.2.0. A file with the
unnamed pair formats as it did.

**After it:** the operator installs 1.2.0 in Inkscape (the three files,
as the README's update steps say), gives each head in
`D:\notehead-configs` its four named stems, and imports them into the
Configurator for its sessions 107 and 108.

---

## Toward 1.3.0: used by hand or by an AI, and open to contributors

From the operator's consultation of 2027-01-01, held in the Trainer with a
survey of the four repositories. The operator wants each of the four tools
usable in two ways: by a person working in the application, and by an AI
that works from published formats, documents and commands, with no window
open. And the four are to be a community's: people contribute, or clone
them and make something better. What the survey found here: the extension
already formats a file with no Inkscape running (`inkex` 1.4.1 from PyPI
is enough), and the README says it has no command line; the format is
prose spread over three README sections and a planning note; nothing
checks a file without changing it; the only samples are test fixtures,
with the unnamed stems; there is no picture, no first-notehead tutorial,
no guide for an AI, no CONTRIBUTING, no CI, and `AGENTS.md` tells a
visitor's AI that it is the orchestrator. Sessions 19–23, proposed as
**1.3.0**, a minor version: a check and documents are added, and the
formatter writes what it wrote. The Configurator's sessions 116–123, the
engine's 59–62 and the Trainer's 141–146 are the same work in those
repositories; the Trainer's session 143 writes the page that joins the
four and waits for this release.

### Session 19: The command line, a check, the format's page and examples

**Why.** An AI asked for a set of noteheads writes SVG and needs three
things a person gets from Inkscape: a command that formats the file, a
command that says whether a file is right, and a page that says what
right is. A person needs the same page. No release: session 23 publishes.

1. Register.
2. **The command line, said and held.** The README's claim that the
   toolkit has no standalone command line goes, and a section *From the
   command line* takes its place: what to install (`pip install -r
   requirements-dev.txt`, or `inkex` alone at the version that file
   pins), and the commands for the Notehead Formatter and the General
   Glyph Formatter with each argument a person or an AI needs
   (`--active_tab`, `--nh_semitones`, `--stem_places`, `--output`,
   `--export_lilypond`, `--lilypond_path`, and the rest as `--help`
   lists them), each with the example file it runs on. The check is that
   every command in the section runs as written, from a test.
3. **A check that changes nothing** (`--check`, or the name as built).
   It reads a file and writes none. It exits 0 when the file holds to the
   format of step 4, and 1 with one line for each fault, naming the
   element by its id, the rule by its number in the format's page, and
   the fix. It covers at least: shapes that are not paths; the ids
   `notehead` and `hollow`; stems that are rects with one of the known
   ids; a named pair with one rect missing; named and unnamed stems in
   one file; the minim pair beside named stems; a transform left on an
   element; the viewport; and `data-lilypond-*` attributes that are
   missing or disagree with the path they describe. A file the formatter
   has just written passes, for every choice of the dialog's controls.
4. **The format's page**, `docs/glyph-svg-format.md`, headed with its
   version, **format 1**. It is the README's *SVG Contract*, *LilyPond
   Path Data Attributes* and *Viewport* sections and the stem rules of
   `docs/planning/configurator-handoff-1.2.0.md`, in one place, each rule
   numbered, with what the Configurator's importer does with each and
   what it refuses. It says that the format is XML and is checked by
   step 3's command, there being no JSON Schema for it. The README keeps
   a short summary and links to the page; the planning note stays as the
   record it is.
5. **Examples**, `examples/`, with a `README.md` that lists them: for a
   solid notehead, a hollow one, a stemless one and a clef, the drawing
   before formatting and the file after, the noteheads with the four
   named stems, and the command that made each. A test makes each again
   and compares byte for byte, and runs the check on each.

**Non-goals.** No change to what the formatter writes, to the dialog or
to the `.inx` files beyond the version line. No new format version: this
writes down format 1 as it is. No web page and no GitHub Pages here.

**Tests.** `test_music_glyph_toolkit.py` (suite `toolkit-unit`): each
rule of the check, passing and failing, with its message.
`test_integration.py` (suite `toolkit-integration`): the check on every
reference in `tests/refs/` the formatter writes, which all pass; the
README's commands; the examples. Suite `release-script`, whole,
untouched.

### Session 20 of 23: Settle what session 19 left to a person

Scope: `music_glyph_toolkit.py`, `docs/glyph-svg-format.md`, `test_music_glyph_toolkit.py`

**Why.** Session 19 finished with work no review accepted. On 2027-01-01, darndestdabbler sent the question to this session. This session starts on top of that work, and nothing is pushed until it passes; then the framework pushes both.

**Card 1 -- Should the work stay as it is, though the reviewer found this wrong with it? Rule 6 ignores duplicate `notehead`/`hollow` IDs inside `<defs>`, so `--check` exits 0 for a document that violates the stated uniqueness contract.**

- The reviewer's concern: An AI-generated SVG places reusable path templates in `<defs>`, a common SVG pattern, and retains `id="notehead"` or `id="hollow"` there while the formatted visible glyph has the same ID. `walk()` skips `<defs>` entirely, so `is_notehead` and the rule-6 duplicate scan see only the visible element and return success. A Configurator importer selecting `#notehead`/`#hollow` can then select the template rather than the rendered glyph, or otherwise operate on an ambiguous ID. This is probable for the plan’s explicit AI-authored-SVG use case and defeats the purpose of `--check` as the format gate.
- The author's reason: The finding is right: rule 6 says exactly one element has the id notehead (and at most one hollow), unqualified, but check_glyph_svg counts only the elements it walks, which skips <defs> and the guidelines layer. The fix is a few lines in the rule 6 block of check_glyph_svg in music_glyph_toolkit.py: count the ids 'notehead' and 'hollow' over root.iter() (the whole document, defs included) rather than over drawn, with a unit test that puts a second <path id="notehead"> inside <defs> of a formatted file and expects the rule 6 line. Left as it is, --check exits 0 for such a file, while the Configurator's importer finds #notehead with getElementById and may read the copy in <defs>, which Inkscape writes before the drawing's layer. The formatter itself never writes such a file (its Apply counts every path whose id contains notehead, defs included, and stops unless there is exactly one), so only a hand-made or AI-made file is affected.
- Where: `music_glyph_toolkit.py`, `docs/glyph-svg-format.md`, `test_music_glyph_toolkit.py`

**What this session does.** It settles the card: it takes the work out, or changes it so that the concern no longer holds. Keeping work on a card is asked for by this section where the concern is met. A session that changes nothing settles nothing, and its cards go back to the person.

**Non-goals.**

- Anything the card does not name.

### Session 21: A first notehead, and the guide for an AI

**Why.** The README tells a person who knows Inkscape what each control
does. It has no picture and no path from an empty canvas to a file the
Configurator takes; and an AI has no page written for it. No release.

1. Register.
2. **The tutorial**, `docs/tutorial.md`, linked first in the README: a
   first notehead from an empty document to a formatted file imported
   into the Configurator, then a hollow one, then a clef. Its pictures of
   the shapes, before and after, are made from `examples/` by a script
   and a test holds them current. Its pictures of the dialog are the
   operator's screenshots, in `docs/images/`, named in the step's notes
   before the session starts; where one is not there the tutorial goes
   without it and the report says so. None is drawn or generated in its
   place.
3. **Using the toolkit with an AI**, `docs/using-with-ai.md`: what to
   give the AI (the format's page, the examples, this page, by their
   addresses on GitHub), the loop it works in (write the shapes as
   paths; format with the command; check; read the faults; correct),
   what it cannot do (see the result: a person looks at the file, or at
   the Configurator's preview), three prompts that work, each run in the
   session and its output kept in `examples/`, and where the file goes
   next, the Configurator, by the address of its own guide.
4. **The README**: the stale sentence about 1.1.0 and the Releases page
   goes; the named stems say which Configurator reads them, checked
   against the Configurator's live version and its changelog; the page
   opens with what the tool is, the two ways to use it and the three
   companions, and links to the page on the Trainer's site that joins
   the four (`https://notationtrainer.darndestdabbler.org/guide/`, the
   page as the Trainer's session 143 names it).

**Non-goals.** No code change. No video.

**Tests.** A test that every link and picture in the README, the
tutorial, the format's page and the AI guide leads somewhere in the
repository, and that every command they give runs. Suites
`toolkit-unit` and `toolkit-integration`, whole.

### Session 22: Contributing, CI, and version 1.3.0

**Why.** Nothing tells a person how to contribute, how the maintainer
would have the work done, or that the code may be cloned and taken
elsewhere; no
test runs on a pull request; and a visitor's AI that opens the
repository reads `AGENTS.md` and takes itself for the orchestrator. No
release: session 23 publishes.

**Before it starts**, the operator: turns GitHub Discussions on for the
repository; gives the address the Code of Conduct names for reports; and
confirms or changes the rule for outside pull requests proposed in
step 2.

1. Register.
2. **`CONTRIBUTING.md`.** How to set up (Python, `pip install -r
   requirements-dev.txt`), run the three suites, and add a test. That
   the licence is CC0 1.0, so a contribution is given to the public
   domain, and that anyone may clone the code and build something else
   from it, with no permission asked. **How the maintainer would have
   the work done**, from the operator's consultation of 2027-01-01: the
   maintainer strongly prefers that a contributor work with
   dabbler-ai-orchestration
   (`https://github.com/darndestdabbler/dabbler-ai-orchestration`), or
   with something equivalent, which is anything that ensures three
   things: that all work is cross-verified by another AI agent, one
   that did not write it; that all work is covered by automated tests;
   and that all work is sufficiently documented. It is a strong
   preference and not a condition: a pull request made another way is
   still read. `AGENTS.md`, `dabbler.yaml` and `docs/sessions/` are how
   this repository is set up for it. The maintainer is happy to help
   any developer get started with dabbler-ai-orchestration, and the
   page says where to ask (Discussions). **Proposed rule for
   a pull request from outside:** it is opened against `main`, CI runs
   the suites, the maintainer reviews it and merges it between sessions,
   and a change too large to review in one reading is asked for in
   parts. Where to ask a question (Discussions) and report a fault
   (Issues).
3. **`CODE_OF_CONDUCT.md`**, the Contributor Covenant 2.1, with the
   operator's address for reports. **`SECURITY.md`**, short: what the
   extension touches, and how to report a fault privately.
4. **`.github/`**: issue forms for a fault (the Inkscape version, the
   file, what happened) and for an idea; a pull request template, which
   asks how the change was cross-verified, which tests cover it and
   what documents it; and a
   workflow that runs the three suites on every pull request and every
   push to `main`, on Python as `requirements-dev.txt` needs it.
5. **`AGENTS.md`, outside the managed fence**, and `CLAUDE.md`'s tail: a
   paragraph for an AI that was not started by Dabbler. It is not the
   orchestrator; to use the toolkit it reads `docs/using-with-ai.md`; to
   contribute it reads `CONTRIBUTING.md`, whose three things asked of
   the work hold for it too. The check is that
   `dabbler bootstrap` leaves the paragraph where it is.
6. **`CHANGELOG.md`** under 1.3.0: the command line documented, the
   check, the format's page, the examples, the tutorial, the AI guide
   and the community files. `version.json` and the two `.inx` files'
   version line say 1.3.0.

**Non-goals.** No change to the extension's behaviour. No release
automation beyond what session 15 built.

**Tests.** The workflow's commands are the suites' own, compared by a
test with `dabbler.yaml`. The dialog's version line equals
`version.json`. All three suites, whole, as before a release.

### Session 23: Release 1.3.0 (release: 1.3.0)

No steps: the framework runs the declared `pack` and `push`, as in
sessions 16 and 18.

**Before it starts:** set `DABBLER_GITHUB_TOKEN` in the environment the
session runs in.

**Version: 1.3.0 — minor.** Sessions 19–22 add the check and the
documents; a file formats as it did.

**After it:** the Trainer's session 143 may name this release's
addresses.

---

### Session 24: Refresh the framework's guidance

**Why.** Session 22 ran `dabbler bootstrap` on a scratch clone to prove
the paragraph for a visitor's AI survives it, and found that the
installed framework writes a newer managed body into `AGENTS.md` than the
one this repository holds: the step and rejection kinds, plan amendment,
the run of record made once after review, keeping what a project is. An
orchestrator reading the old body follows rules the router no longer
keeps. No change to the extension; no release.

1. Register.
2. **Run `dabbler bootstrap`** at the repository root, with no options.
   It rewrites the managed sections of `AGENTS.md` and `CLAUDE.md`,
   reinstalls the commit guard, and commits the files it wrote as
   *Set up Dabbler*. If the commit guard or the session refuses that
   commit in the middle of a step, report the step blocked with what it
   printed: the operator then runs `dabbler bootstrap` between sessions,
   and this session closes with nothing else to do.
3. **Check what it changed.** Only the text between the
   `dabbler:managed` markers of `AGENTS.md` and `CLAUDE.md` differs. The
   paragraph *If Dabbler did not start you* stays above the fence in
   `AGENTS.md`, and its Claude Code counterpart after the fence in
   `CLAUDE.md`, word for word. The repository is named
   `inkscape-music-glyph-toolkit` in the heading. Any other file
   bootstrap touched is put back.

**Non-goals.** No hand edit inside the fence. No change to
`dabbler.yaml`, the suites, the extension or the documents.

**Tests.** None new: no suite covers `AGENTS.md` or `CLAUDE.md`. All
suites, whole, as at every close, prove nothing else moved.

---

### Session 25: The four tools' page, and the Trainer as it is, in the README

**Why.** From the operator's request of 2027-01-01, in a consult on his
blog post about the four tools, on the day it went live with links that
lead here. Under the table of companions the README says "The guide to
the four tools" and links `https://notationtrainer.darndestdabbler.org/guide/`,
which is the front page of the Trainer's own guide. The page there that
takes a reader through the four tools is
`https://notationtrainer.darndestdabbler.org/guide/make-your-own.html`,
*Make your own notation and lessons*. The Trainer's row, "drills a
student in a notation the Configurator made", is still true and says
less than the Trainer's 1.1.0 does; the Configurator's session 128 and
the engine's session 64 give their rows one wording, and this row takes
it too. No change to the extension; no release.

1. Register.
2. **The guide's link.** The sentence under the table links *Make your
   own notation and lessons* at its own address, as the page that takes a
   reader through the four tools.
3. **The Trainer's row.** Read the Trainer's `README.md`, in its
   repository beside this one or on GitHub, for what it does now. The row
   names no count of instruments or notations, so it does not go out of
   date at the Trainer's next release. Proposed, in this table's own
   manner: "teaches a student to play from a notation the Configurator
   made, on their own instrument: each bar is heard and then played, with
   the fingering shown on a picture of the instrument". If the
   Configurator's or the engine's README already carries its new row, use
   its words where this table's column allows.
4. **The same words elsewhere.** Look through `README.md`,
   `CONTRIBUTING.md`, `docs/`, `examples/README.md` and `tests/README.md`
   for another description of the Trainer or another link to the guide as
   the four tools' page, and bring each into line.

**Non-goals.** No change to `music_glyph_toolkit.py`, the `.inx` files,
the examples or any reference file. No change to a command or a code
block in the README, which the integration suite runs as written. No
changelog entry and no new version. Nothing is written in another
repository.

**Tests.** None new: a test that named the sentence's words would only
repeat the file. All suites, whole, as at every close; the integration
suite proves that the README's commands and its LilyPond example still
run.

**After it:** the operator opens the README on GitHub and follows the
guide's link to the page with the four tools.
