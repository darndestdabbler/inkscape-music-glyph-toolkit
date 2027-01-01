# Project work plan — sessions

**Written by `dabbler` as a fold of `activity-log.json`.**
Hand edits are overwritten by the next append. The record is the log;
this page is one view of it.

---

## Sessions

The numbered sessions are declared from `session-plan.md`; each one's task is what its own plan step declared.

| # | Session | Releasable | Declared |
| ---: | --- | --- | --- |
| 1 | Author or import the solution plan | no | 2026-10-30 |
| 2 | Challenge the plan, then break it into numbered sessions | no | 2026-10-30 |
| 3 | The integration suite runs from a clean clone | no | 2026-10-30 |
| 4 | Minim stem anchors | no | 2026-10-30 |
| 5 | Documentation and guidance cleanup | no | 2026-10-30 |
| 6 | Packaging | no | 2026-10-30 |
| 7 | Release 1.0.0 (release: 1.0.0) | yes | 2026-10-30 |
| 8 | Update never destroys or resets the user's drawing | no | 2026-11-02 |
| 9 | Honour transforms and parse every path | no | 2026-11-02 |
| 10 | Tests that can fail | no | 2026-11-03 |
| 11 | Export that compiles, documentation that is true | no | 2026-11-03 |
| 12 | Release 1.0.1 (release: 1.0.1) | yes | 2026-11-03 |
| 13 | Installation a newcomer can follow, and a dialog that says its version | no | 2026-12-22 |
| 14 | Release 1.0.2 (release: 1.0.2) | yes | 2026-12-22 |
| 15 | One action, or the right one inferred | no | 2026-12-22 |
| 16 | Release 1.1.0 (release: 1.1.0) | yes | 2026-12-23 |
| 17 | Side stems and middle stems, named | no | 2026-12-23 |
| 18 | Release 1.2.0 (release: 1.2.0) | yes | 2026-12-23 |
| 19 | The command line, a check, the format's page and examples | no | 2027-01-01 |
| 20 | Settle what session 19 left to a person | no | 2027-01-01 |
| 21 | A first notehead, and the guide for an AI | no | 2027-01-01 |
| 22 | Contributing, CI, and version 1.3.0 | no | 2027-01-01 |
| 23 | Release 1.3.0 (release: 1.3.0) | yes | 2027-01-01 |
| 24 | Refresh the framework's guidance | no | 2027-01-01 |
| 25 | The four tools' page, and the Trainer as it is, in the README | no | 2027-01-01 |

### Session 1 — Author or import the solution plan

**Releasable: no.**

Import the operator-approved wrap-up brief (docs/planning/brief.md) into the repository's existing plan by amending docs/planning/project-plan.md, as both the session plan and the brief direct for a repository that already keeps one (no solution-plan.md is created). The amended plan states the actionable objective (reliable-for-simple-exploration 1.0.0, public under CC0, first stage of the three-tool pipeline) with its scope, out-of-scope list and success criteria; the Production split the brief answers (one module, the repository itself, running inside the user's Inkscape and reaching no database); the Handoff artifacts (the .inx and .py copied into the Inkscape user extensions folder, released as a git-archive source zip plus an annotated v1.0.0 tag read from version.json); the single module's responsibility, contract (inputs, guaranteed data-* output, failure behaviour) and why no further cut is made; the refreshed current state on 2026-10-30 (Phase A done, Phase B settled by the Configurator's rebuilt importer, 117 unit tests, integration suite broken from a clean clone); and the remaining work as feature areas T1 (integration suite from a clean clone), T2 (minim stem anchors), T3 (documentation and guidance cleanup plus version.json), a packaging session and a Release 1.0.0 session (major version, first release), together with the brief's constraints.

### Session 2 — Challenge the plan, then break it into numbered sessions

**Releasable: no.**

Challenge the cuts in docs/planning/project-plan.md and record the answers in a new rationale subsection of that plan: whether the single module (the repository itself) should stay one, whether each promise in its contract is something a test can prove (and which suite proves it, given that the run of record has no inkex so Tier 2 can only skip there), whether the dependency direction hides the decisions most likely to change (the SVG data-* contract the Configurator reads), and the deferred items (clef/glyph management stays deferred to the Configurator; Tier 2 reference freezing is decided as a skip-with-reason rather than frozen references; no skeleton session and no hang limit, with the reasons). It also settles the open T2 question from the Configurator's own importer and session plan: minim anchors are emitted as data-stem-minim-up-x/y and data-stem-minim-down-x/y attributes on #notehead in SVG units, read from user-drawn stem-minim-up / stem-minim-down rects, with matching Y-inverted /100 defines in the .ly export. Then append numbered sessions 3-7 to docs/sessions/session-plan.md: Session 3 the integration suite from a clean clone (T1, which also declares the second suite in dabbler.yaml, standing in for the skeleton), Session 4 minim stem anchors (T2), Session 5 documentation and guidance cleanup plus version.json (T3, Policy: fast), Session 6 packaging (the packaging: block only, checked with dabbler packaging --rehearse), and Session 7 Release 1.0.0 (release: 1.0.0) with no steps, proposed as a major version for the operator to approve.

### Session 3 — The integration suite runs from a clean clone

**Releasable: no.**

Make test_integration.py run green from a clean clone at the repository root and declare it as the second suite. Its fixture paths point at tests/ (where the SVGs already sit), sys.path points at the file's own directory, the source-file reads that still build paths from TEST_DIR and ".." (near lines 259, 269 and 437) point at the root, and every open() passes encoding="utf-8". Tier 2 is defined only when inkex is importable and its expected references exist; otherwise one test skips with the stated reason, and the module docstring says so. requirements-dev.txt names pytest. test_music_glyph_toolkit.py gains tests for parse_semitones: a valid value, a non-numeric value and an out-of-range value, the last two raising with their messages. dabbler.yaml declares toolkit-integration (python -m pytest -q test_integration.py, without -X utf8, expensive, whole_at_close, runs_whole) in place of the comment saying it is not declared, and tests/README.md and README.md describe the real layout and commands and what each tier covers, without hard-coded test counts.

### Session 4 — Minim stem anchors

**Releasable: no.**

Teach the toolkit a second, user-drawn stem placemarker pair for minims, travelling as rects (<rect id="stem-minim-up">, <rect id="stem-minim-down">) with no data-stem-minim-* attributes. In music_glyph_toolkit.py the two ids join STEM_IDS, so every place that consults it (MCLZ normalization, transform baking, export validation, the glyph safety check, lilypond-data embedding, path export) treats them exactly like stem-up/stem-down; "Update SVG Canvas" never removes or moves them (only the regular stems are regenerated), counts them in the full-view bounds and the guideline extent, and aborts naming the missing id when only one of the pair is present. Three small pure functions carry the logic: stem_attachment_point (bottom-centre of an up rect, top-centre of a down rect, in SVG units), stem_define (the '#(define name '(x . y))' line, /100 with Y inverted), and minim_stem_pair (given the minim rects found, returns both or none and aborts on a half pair naming the missing one). The .ly export uses them for the existing stem defines (output unchanged) and adds -stem-minim-up / -stem-minim-down defines beside them when the pair is present. test_music_glyph_toolkit.py gains tests named after those functions covering presence, absence, a half pair and Y inversion, and the README documents the pair in a short SVG contract section and adds a workflow step for drawing it after the first "Update SVG Canvas".

### Session 5 — Documentation and guidance cleanup

**Releasable: no.**

Retire the v1 guidance files and finish the README for 1.0.0. The v1 change-log (docs/session-sets/001-docs-reconciliation/change-log.md) records a one-off docs reconciliation and yields no durable lesson, and lessons-learned.md, lessons-archive.md and project-guidance.md hold only template placeholders and retired `python -m ai_router` instructions, so all three are deleted; no markdown link points at them, and the plain-text mentions in the plans and transcripts are history and stay. The README gains a Status line (1.0.0, complete for its scope), a Known limitations list (Inkscape required; text must be converted to paths; data-* attributes go stale after manual edits until re-run; Tier 2 tests need Inkscape's Python) and a link to the Chromatic Notation Configurator as what the SVGs are for, with no claim about generating any named notation system. A root version.json reading { "version": "1.0.0" } is added.

### Session 6 — Packaging

**Releasable: no.**

Replace the commented packaging example at the end of dabbler.yaml with a real `packaging:` block that declares only a `pack` (no `push`): argv ["git", "archive", "--format=zip", "--output={output}/inkscape-music-glyph-toolkit-1.0.0.zip", "HEAD"]. The block is proven by `dabbler packaging --rehearse`, which runs the pack and pushes nothing.

### Session 7 — Release 1.0.0 (release: 1.0.0)

**Releasable: yes.**

Release 1.0.0: the framework packs and publishes what is on the trunk.

### Session 8 — Update never destroys or resets the user's drawing

**Releasable: no.**

Make Update (the SVG-processing mode of MusicGlyphToolkit) never destroy or reset the user's drawing, and prove it by tests that run the real MusicGlyphToolkit class with inkex from PyPI on the SVG fixtures in tests/. H1: process_notehead stops using svg.get_current_layer(); it works on the notehead's own layer, the nearest layer ancestor of the notehead outside the guidelines layer (the document root if there is none), and moves the notehead, hollow and stems out of the guidelines layer if they are in it. generate_guidelines no longer deletes the whole guidelines layer: it reuses it and replaces only its generated guideline-semi-* groups, so shapes the user put there survive. M7: every Update strips all data-lilypond-* attributes before embedding the current mode's. Notehead mode keeps data-semitone-height only on #notehead. Glyph mode removes the stem-up, stem-down and minim stem rects. M2, M3: existing stem-up/stem-down rects are kept where the user put them and regenerated only when missing (they are still removed when Stem placemarkers is unchecked). When a run recentres or rescales the notehead, all four stem rects get the same translate and scale as the paths, so they stay where they were relative to the notehead. That makes the README's 're-run after edits' advice true, and the README says so where it describes stems. inkex is added to requirements-dev.txt, and test_music_glyph_toolkit.py imports the real inkex in place of its mock.

### Session 9 — Honour transforms and parse every path

**Releasable: no.**

Make the toolkit honour transforms and parse every path (audit H2, M8, L2, L3, L4). H2/M8: _bake_transforms is rewritten so it first pushes every group and layer transform down onto that group's children and clears it from the group, then bakes each non-stem path's resulting transform into its d (normalising arcs to cubics first, as now) and replaces each stem rect that carries a transform, including Inkscape's flipped rect (scale(-1,1) with negated x), by its transformed axis-aligned box with the transform removed. Both Update modes already call it before measuring; export_lilypond also calls it on its in-memory document before validation and measuring, so a stem flipped or a path rotated after Update exports where the user sees it (export never saves the document). The README's SVG Contract states that no path or stem rect in the output, nor any group or layer above one, carries a transform. Tests in test_music_glyph_toolkit.py run MusicGlyphToolkit itself on a rotated group, a flipped group, a translated legacy layer and a flipped stem rect (Update), plus an export of a flipped stem rect with HOME/USERPROFILE pointed at tmp_path. L2: parse_and_normalize reads arc flags one character at a time, so compact flags (a1 1 0 0110 10, A 50 50 0 10100 0) parse correctly, and a flag that is not 0 or 1 raises AbortExtension instead of dropping the arc. L4: _read_rects aborts when an element with a stem id is not a <rect>, saying to draw it as a rectangle; process_notehead aborts the same way instead of silently replacing a <path> stem, so both Update and export refuse path stems. L3: the strict MCLZ checkbox is removed from the .inx, add_arguments and effect() (Update always normalises, which export validation requires anyway), and from the Tier 2 option lists in test_integration.py, whose TestMCLZDisabled class, describing behaviour that never existed, is deleted. Each of L2, L3 and L4 gets a unit test.

### Session 10 — Tests that can fail

**Releasable: no.**

Make the integration tests able to fail. M9: the Tier 2 classes in test_integration.py subclass inkex.tester.TestCase with ComparisonMixin, override datadir() so inkex reads references from tests/refs/, and skip only when inkex is not importable (the frozen-reference condition goes). The references are frozen with inkex 1.4.1 from PyPI (EXPORT_COMPARE=2), one per fixture and argument set, and a new fixture tests/notehead_minim.svg (a notehead with the minim stem pair, taller than the regular stems) gets its own comparison so the full view's stem bounds are covered. Corrupting one reference must make Tier 2 fail. M10: the vacuous Tier 3 checks are replaced: test_y_inversion parses the first curveto exactly; the embed-order check runs the effect with --round_decimals=0 and requires each data-lilypond-glyph to equal the Scheme of the rounded d; the stem-define, stem-exclusion and header tests run the real LilyPond export on an Update output and read the .ly; the source-grep tests run the effect and read the attributes instead. The audit's six mutants (stem anchors, rect placement, data attribute wrapper, minim bounds, stale cleanup, Y inversion) are applied one at a time to a scratch copy of the tree; each must make a suite fail, and the result goes in the step's notes. Both READMEs, the test file docstring and the dabbler.yaml comment describe Tier 2 as it now is, with the real regeneration command, and the --create-references claim is removed.

### Session 11 — Export that compiles, documentation that is true

**Releasable: no.**

Make the LilyPond export and its documentation true. In the export (music_glyph_toolkit.py export_lilypond): write the .ly as UTF-8, fall back to the base name `music-glyph` when the cleaned document name is empty, build the whole text before opening the file so a failed export leaves no empty file behind, strip control characters and newlines from the document name before it goes into the `Generated from` comment, and correct the header's usage comment to the five-argument `make-path-stencil` that LilyPond 2.24 and 2.26 take. Correct the README's `make-path-stencil` example to the same call using a real exported variable name, and add a test in test_integration.py that exports a fixture, appends the README example and compiles it with LilyPond when `lilypond` is on PATH, skipping with a reason otherwise; add integration tests for a non-ASCII and a newline-bearing document name and for a failed export writing no file. Then fix the README's macOS user-extensions path for Inkscape 1.x, call the /100 coordinates semitone units (divide by 100) everywhere they are called staff-space units (code comments, the .ly header, README, test docstrings), state in the README that a consumer converts semitones to staff spaces by dividing by its staff's semitones per staff space as the Configurator does from 1.0.1, and make §7 of docs/CNB-LY-EXPORT-SPEC-v1_2.md agree with what the code writes. Finally add a .gitattributes marking `.vscode/`, `AGENTS.md`, `CLAUDE.md`, `dabbler.yaml`, `docs/sessions/`, `docs/session-sets/`, `docs/transcripts/` and `docs/planning/` export-ignore so the release zip holds only what a user installs or reads, set version.json to 1.0.1, rename the packed zip in dabbler.yaml to 1.0.1, add CHANGELOG.md entries for 1.0.0 and 1.0.1, and list the resulting archive contents in the step's notes.

**Amended after acceptance:**

- 2026-11-03 — step 'release-hygiene': its files: README's Status line says 1.0.0; it must say 1.0.1 once version.json does (claude-code (anthropic, claude-opus-5-5))
- 2026-11-03 — step 'release-hygiene': its checks: The declared check fed git check-attr --stdin with CRLF on Windows, so git saw quoted unknown paths and the exclusion test could not fail; paths now go as arguments, with a guard that every returned path is a tracked one, and the README status line is checked (claude-code (anthropic, claude-opus-5-5))

### Session 12 — Release 1.0.1 (release: 1.0.1)

**Releasable: yes.**

Release 1.0.1: the framework packs and publishes what is on the trunk.

### Session 13 — Installation a newcomer can follow, and a dialog that says its version

**Releasable: no.**

Make the toolkit's installation something a newcomer can follow and verify, and let the dialog say which version is loaded. The .inx gains a first label reading 'Music Glyph Toolkit <version>' matching version.json, which moves to 1.0.2, with a unit test that the two agree; the README's Installation becomes an Install section (where the two files come from, the per-platform user extensions folder with the Windows notes and Preferences > System > User extensions as the authority, no Python or pip needed, restart, verify by the menu entry and the version line) and an Update section (replace both files, restart, check the version line, and the symptoms of a stale copy); CHANGELOG.md gains a 1.0.2 entry naming the version label and the new instructions.

### Session 14 — Release 1.0.2 (release: 1.0.2)

**Releasable: yes.**

Release 1.0.2: the framework packs and publishes what is on the trunk.

### Session 15 — One action, or the right one inferred

**Releasable: no.**

Make the toolkit one action, split into two menu entries, and get the release zip onto the GitHub Releases page. The operator approved these at planning time: (a) Apply always updates the canvas. A tick box, 'Also export to LilyPond (.ly)', also writes the .ly from the drawing just updated. The Action menu goes, and so do the export's validation and its 'canvas left unchanged' abort, so a file that has never been formatted can no longer fail an export. (b) Notehead Formatter and General Glyph Formatter become separate entries under Extensions > Music Typography: two .inx files share music_glyph_toolkit.py, and each dialog shows only its own settings. (c) A LilyPond output-file field is added; left blank, it writes <name>.ly to the Desktop as before. Exploration found one idempotence bug, which this session fixes first: the first Update measures the viewport before rounding the paths, so a second Update moves width, viewBox and guidelines by 0.001 (arcs and glyph fixtures). A test then runs Update twice and compares the two documents byte for byte. A design note in docs/planning records these answers. The integration suite runs the dialog's combinations on an unformatted diamond (relative commands, layer transform) and on a formatted one. README Install/Update (three files, the old .inx deleted, the zip on the Releases page from 1.1.0, until then the repository-root files), the CHANGELOG, version 1.1.0 and a handoff note for the Configurator tutorial follow. dabbler.yaml packs a zip named from {version} and pushes it to a GitHub Release with a small stdlib script that takes the token through argv. Session 16's text is amended to say so.

**Amended after acceptance:**

- 2026-12-23 — step 'release-push': its files: tools/ is the first Python folder below the root; .gitignore ignored only /__pycache__/, so the release-script suite's bytecode cache showed as tree changes. Ignore __pycache__/ at any depth. (claude-code (anthropic, claude-opus-5-5))

### Session 16 — Release 1.1.0 (release: 1.1.0)

**Releasable: yes.**

Release 1.1.0: the framework packs and publishes what is on the trunk.

### Session 17 — Side stems and middle stems, named

**Releasable: no.**

Teach the Notehead Formatter four named stems, stem-up-side, stem-down-side, stem-up-middle and stem-down-middle, so one notehead file carries both places, and prepare release 1.2.0 (a minor version; session 18 publishes). A short design note in docs/planning comes first, with drawings of the operator's oval, kite, heart and parallelogram from D:\notehead-configs, and the operator approves it before any code changes. It settles where a middle stem goes (centred on x = 0, the up stem's bottom on the highest and the down stem's top on the lowest crossing of the centre line with the outline, or the box's top and bottom where the line misses it), and how far that is from each hand-placed middle. It also settles the two dialog controls, --stem_places (both, the default; side; middle; unnamed, which is the toolkit before 1.2.0) and --unnamed_pair (ask, the default; side; middle), the colours, and the message drawn when a name and a position disagree. The code then reads the four ids wherever it reads stem-up and stem-down today. It generates the missing stems of the places chosen and keeps the ones the file has. It stops, naming the rect and the fix and changing nothing, on a half named pair, on an unnamed pair left at 'Stop and ask', on named stems with 'One unnamed pair', and on a minim pair with named stems. When asked, it renames the unnamed pair to a place, each rect where it is, and then warns about any stem whose position disagrees with its name, renaming nothing. The .ly export writes one define per stem rect in a fixed order. Applying again changes nothing for every choice, and the existing references, run with --stem_places=unnamed, keep their bytes under new names. README, tests/README.md, both .inx files, CHANGELOG 1.2.0, version.json and a Configurator handoff note follow.

**Amended after acceptance:**

- 2026-12-23 — step 'rename-and-warn': its files: The Tier 2 harness fails any run that writes a message, and Middle stems on the 1.1.0 diamond (side-placed stems) rightly writes the disagreement message; the fourth comparison is Middle only with Side stems instead, and the message is tested in the unit suite. (claude-code (anthropic, claude-opus-5-5))

### Session 18 — Release 1.2.0 (release: 1.2.0)

**Releasable: yes.**

Release 1.2.0: the framework packs and publishes what is on the trunk.

### Session 19 — The command line, a check, the format's page and examples

**Releasable: no.**

Give the toolkit a command line that is written down and held by tests, a check that changes nothing, a page that defines the glyph SVG format, and worked examples, without changing what the formatter writes, the dialogs or the .inx files. docs/glyph-svg-format.md, headed format 1, gathers the README's SVG Contract, LilyPond Path Data Attributes and Viewport sections and the stem rules of the 1.2.0 Configurator handoff into numbered rules, each with what the Configurator's importer does with it and what it refuses, and says the format is XML checked by the toolkit's own check (no JSON Schema); the README keeps a short summary that links to it. music_glyph_toolkit.py gains --check, which reads one SVG, writes nothing, and exits 0 when it holds to format 1 or 1 with one line per fault naming the element id, the rule number and the fix, covering at least: shapes that are not paths, the notehead and hollow ids, stems that are rects with known ids, a named pair missing a rect, named and unnamed stems together, the minim pair beside named stems, a transform left on an element, the viewport, and data-lilypond-* attributes missing or disagreeing with their path. Unit tests cover each rule passing and failing with its message; integration tests run the check on every formatter-written reference in tests/refs/ and on the formatter's output for every combination of the dialog's controls. examples/ holds a solid, a hollow and a stemless notehead and a clef, each as drawn and as formatted (the noteheads with the four named stems), with a README.md listing each and the command that made it; a test remakes each byte for byte and checks it. The README's claim that there is no standalone command line goes, replaced by a section 'From the command line' giving the install and the Notehead and General Glyph Formatter commands with their arguments, each on an example file, and a test runs every command in that section as written. No release: session 22 publishes.

### Session 20 — Settle what session 19 left to a person

**Releasable: no.**

Settle session 19's card by meeting the reviewer's concern: rule 6 of check_glyph_svg in music_glyph_toolkit.py counts the elements with the id 'notehead' or 'hollow' over the whole document (root.iter(), <defs> and the guidelines layer included) rather than only the drawn elements, and reports every such element other than the drawn notehead and hollow it reads, so --check exits 1 for a file whose <defs> holds a second #notehead or #hollow. A unit test in test_music_glyph_toolkit.py puts a second path with each id inside <defs> of a formatted file and expects the rule 6 line, and docs/glyph-svg-format.md says that rule 6's one-id count covers the whole file, <defs> and the guidelines layer included.

### Session 21 — A first notehead, and the guide for an AI

**Releasable: no.**

Session 21 writes the documents that take a person from an empty Inkscape canvas to a file the Configurator imports, and an AI from a prompt to a checked file, with no change to the toolkit's code. A small script, tools/tutorial_pictures.py, makes the tutorial's before-and-after pictures of the shapes as SVG files under docs/images/tutorial/ from the drawings and formatted files in examples/ (the formatted ones shown at their full-view, so the stems show), and its test, tools/test_tutorial_pictures.py, run as its own suite in dabbler.yaml, holds them current. docs/tutorial.md walks a first solid notehead from an empty document to a formatted file imported into the Configurator, then a hollow one, then a clef; docs/images/ has no operator screenshots of the dialog, so the tutorial goes without them and the report says so, and none is drawn in their place. Three prompts for an AI are run in the session by the loop the guide teaches (write the shapes as paths, format with the command, check, read the faults, correct), and each drawing and formatted file is kept in examples/ with its command in examples/README.md, where the existing examples test makes each again. docs/using-with-ai.md says what to give the AI by its GitHub address, the loop, what the AI cannot do (see the result), the three prompts, and where the file goes next, the Configurator's own AI guide. The README loses the stale 1.1.0 Releases sentence, says the named stems are read by the Configurator from 1.5.0 (its live version 1.6.0, checked against its changelog), and opens with what the tool is, its two ways of use, its three companions and the Trainer's page that joins the four. A test in test_integration.py holds every link and picture of the README, the tutorial, the format's page and the AI guide to a file and heading in the repository, and runs every command they give.

### Session 22 — Contributing, CI, and version 1.3.0

**Releasable: no.**

Add the community files the repository lacks and set the version to 1.3.0, without changing the extension's behaviour. CONTRIBUTING.md says how to set up, run the suites and add a test; that the code is CC0 1.0, so a contribution goes to the public domain and anyone may clone and build on it without asking; that the maintainer strongly prefers, but does not require, work done with dabbler-ai-orchestration or an equivalent that ensures cross-verification by another AI agent, automated test coverage and sufficient documentation, with help offered in Discussions; the confirmed rule for an outside pull request; and where to ask (Discussions) and report (Issues). CODE_OF_CONDUCT.md is the Contributor Covenant 2.1 naming darndestdabbler@gmail.com for reports, and SECURITY.md says what the extension touches and how to report privately. .github/ gets issue forms for a fault and an idea, a pull request template asking how the change was cross-verified, tested and documented, and a workflow running every suite in dabbler.yaml on each pull request and push to main, held to dabbler.yaml by a test. AGENTS.md (outside the managed fence) and CLAUDE.md's tail get a paragraph for an AI not started by Dabbler, which bootstrap must leave in place. CHANGELOG.md records 1.3.0, and version.json and both .inx labels say 1.3.0.

### Session 23 — Release 1.3.0 (release: 1.3.0)

**Releasable: yes.**

Release 1.3.0: the framework packs and publishes what is on the trunk.

### Session 24 — Refresh the framework's guidance

**Releasable: no.**

Refresh the framework's managed guidance in AGENTS.md and CLAUDE.md by running `dabbler bootstrap` at the repository root with no options, then confirm that only the text between the dabbler:managed markers changed: the paragraph 'If Dabbler did not start you' stays above the fence in AGENTS.md and its Claude Code counterpart after the fence in CLAUDE.md, word for word; the heading names inkscape-music-glyph-toolkit; and any other file bootstrap touched is put back. No hand edit inside the fence, no change to dabbler.yaml, the suites, the extension or the documents, and no release.

### Session 25 — The four tools' page, and the Trainer as it is, in the README

**Releasable: no.**

Bring the README's description of the companions up to date with the Trainer's 1.1.0 and the page that takes a reader through the four tools: the sentence under the table of companions links 'Make your own notation and lessons' at https://notationtrainer.darndestdabbler.org/guide/make-your-own.html instead of the guide's front page, and the Trainer's row takes the wording the Configurator's and the engine's READMEs now give it (teaches a student to play from a notation the Configurator made, on their own instrument: each bar heard and then played, with the fingering shown on a picture of the instrument), naming no count of instruments or notations. CONTRIBUTING.md, docs/, examples/README.md and tests/README.md are checked for another description of the Trainer or link to the guide; a search finds none outside the README and the session transcripts, which are records and stay as they are. No code, .inx, example, reference file, command or code block changes; no changelog entry, no version, nothing written in another repository.
