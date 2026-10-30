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

### Session 1 — Author or import the solution plan

**Releasable: no.**

Import the operator-approved wrap-up brief (docs/planning/brief.md) into the repository's existing plan by amending docs/planning/project-plan.md, as both the session plan and the brief direct for a repository that already keeps one (no solution-plan.md is created). The amended plan states the actionable objective (reliable-for-simple-exploration 1.0.0, public under CC0, first stage of the three-tool pipeline) with its scope, out-of-scope list and success criteria; the Production split the brief answers (one module, the repository itself, running inside the user's Inkscape and reaching no database); the Handoff artifacts (the .inx and .py copied into the Inkscape user extensions folder, released as a git-archive source zip plus an annotated v1.0.0 tag read from version.json); the single module's responsibility, contract (inputs, guaranteed data-* output, failure behaviour) and why no further cut is made; the refreshed current state on 2026-10-30 (Phase A done, Phase B settled by the Configurator's rebuilt importer, 117 unit tests, integration suite broken from a clean clone); and the remaining work as feature areas T1 (integration suite from a clean clone), T2 (minim stem anchors), T3 (documentation and guidance cleanup plus version.json), a packaging session and a Release 1.0.0 session (major version, first release), together with the brief's constraints.

### Session 2 — Challenge the plan, then break it into numbered sessions

**Releasable: no.**

Challenge the cuts in docs/planning/project-plan.md and record the answers in a new rationale subsection of that plan: whether the single module (the repository itself) should stay one, whether each promise in its contract is something a test can prove (and which suite proves it, given that the run of record has no inkex so Tier 2 can only skip there), whether the dependency direction hides the decisions most likely to change (the SVG data-* contract the Configurator reads), and the deferred items (clef/glyph management stays deferred to the Configurator; Tier 2 reference freezing is decided as a skip-with-reason rather than frozen references; no skeleton session and no hang limit, with the reasons). It also settles the open T2 question from the Configurator's own importer and session plan: minim anchors are emitted as data-stem-minim-up-x/y and data-stem-minim-down-x/y attributes on #notehead in SVG units, read from user-drawn stem-minim-up / stem-minim-down rects, with matching Y-inverted /100 defines in the .ly export. Then append numbered sessions 3-7 to docs/sessions/session-plan.md: Session 3 the integration suite from a clean clone (T1, which also declares the second suite in dabbler.yaml, standing in for the skeleton), Session 4 minim stem anchors (T2), Session 5 documentation and guidance cleanup plus version.json (T3, Policy: fast), Session 6 packaging (the packaging: block only, checked with dabbler packaging --rehearse), and Session 7 Release 1.0.0 (release: 1.0.0) with no steps, proposed as a major version for the operator to approve.
