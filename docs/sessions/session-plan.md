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
