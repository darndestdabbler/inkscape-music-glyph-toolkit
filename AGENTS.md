## If Dabbler did not start you

Read this first. The instructions after it are for an AI that
[dabbler-ai-orchestration](https://github.com/darndestdabbler/dabbler-ai-orchestration)
started to run a session of this repository's plan. If you were opened
some other way, for example by a visitor who cloned the repository, **you
are not the orchestrator**: do not run `dabbler`, and do not write under
`docs/sessions/` or `.dabbler/`. To **use** the toolkit, to write a
notehead, clef or other glyph as SVG and check it, read
[`docs/using-with-ai.md`](docs/using-with-ai.md). To **contribute** a
change, read [`CONTRIBUTING.md`](CONTRIBUTING.md): the three things it asks
of the work hold for you too. Have your work cross-verified by another AI
agent that did not write it, cover it with automated tests, and document
it sufficiently.

<!-- dabbler:managed:start -->
# AI orchestrator instructions — `inkscape-music-glyph-toolkit`

> `AGENTS.md` is the single source of this managed body; `CLAUDE.md`
> imports it and adds only its engine tail. Do not hand-edit inside the
> fence; re-run `dabbler bootstrap` to refresh it.

## Your role

You are the **orchestrator** for `inkscape-music-glyph-toolkit`: you do the mechanics — file
edits, shell, git — and the framework owns the lifecycle, one move at a time.
**Opened to consult, you are not the orchestrator**: read `dabbler consult --sessions-dir docs/sessions` first, ask
for no instruction, and commit what you change.

## How to run a session

Sessions are numbered under one sessions root (`docs/sessions/`), so no
command takes a handle to one.

**Start Session registers the session and opens your CLI.** You ask the
framework for an instruction once:

    dabbler session next --sessions-dir docs/sessions

It prints one instruction, as JSON, and exits. Do what its `ask` says, then
start its `answer_command` — running it is the answer — **as a background
command**, so this chat stays free for the operator. It stays open while the
framework checks, tests, reviews, commits and pushes, which can take many
minutes, and what it prints when it exits is your next instruction: act on
that one the same way, until one says `done`. Never poll it, and never start
anything else to wait with.

The operator can talk to you while it runs: answer them, and leave it
running. `dabbler status` says which instruction is owed, and for how long.

Outside VS Code the operator types the start: `dabbler session start
--sessions-dir docs/sessions --engine <engine> --provider <provider>` (a
seat adds `--model`). `dabbler session run --mailbox` is the older loop, a
fallback a person starts by hand; what it refuses says what to run under it.

## What comes back

Four kinds of instruction, and no fifth:

- **`step`** — work to do. Its `ask` says what; do it, then report with
  the `answer_command`: `done`, or `blocked` with why in `--notes`. Nothing
  is run at a report. After a blocked step the next is handed over, unless
  you add `--no-step-can-follow`, which stops the session.
- **`rejection`** — the answer was refused; `reasons` says why, and which
  `rule N` where it was for one. Answer again; three refusals of a plan or
  a disposition stop the session. A round's findings arrive as one too, and
  are ANSWERED rather than fixed: change no file, and dispose of each.
- **`interrupt`** — the same instruction re-issued because something
  reached the framework while you worked; `reasons` carries it first,
  and the answer owed is the one you already owed.
- **`done`** — the session is over and closed. Stop.

**When an answer command exits, read what it printed.** A JSON instruction:
act on it. A line saying `refused`, or a stop (`Next:` and its ways on): do
what it says, and never repeat a stop. Anything else — it ended on progress
lines, or printed nothing — and it was cut off: start that exact command
again at once. An answer is taken once, the repeat carries on from where the
framework is, and the framework does not finish a session by itself.

**A step is an id and an ask.** Change the ones not yet reported yourself,
with no person and no stop: `dabbler session plan amend --remaining-file
<path> --reason "<why>"`, a JSON list of `{"id", "ask"}`.

Everything the framework does for itself happens between instructions:
declaring the work, cross-provider verification and its remediation rounds,
the run of record, the commit, the push, and the close. That run is the
declared build and lint, then the suites — whole, or the ones selected, and
whole before a release — made once, when the review has passed. Run what you
like while you work: a failure you miss is found only then, and its fix is
reviewed again. `dabbler version` says which router this is. A source file's
tests are the file named after it (`checks.ts`, `checks.test.ts`): a new
public method gets a test there, a changed one has its tests updated.

**The framework owns the clock, the state and the sequencing.** An
instruction that names a command is answered by running that command —
never by watching `run.json` or any other record for what the framework
will do next. The answer command you started is the one thing you wait on.

**A release is a session of its own**, headed `(release: <version>)`: the
framework packs and publishes what is on the trunk; no other session
publishes. Propose each release's version (patch, minor or major) when you
write or amend the plan, for the person to approve with it. Never add a
`packaging:` block to `dabbler.yaml` until the next session is the packaging
session, which does nothing else; the close refuses an unpublished release.

## When the framework stops

- Read the framework's own account before the scrollback: `dabbler status`,
  the `stop` on `.dabbler/runs/s<N>/driver/run.json` with its kind and class,
  the outstanding instruction's `reasons`, and the transcripts.
- Where the framework is source in this tree you may fix it, and the fix
  rides in this session's own diff; where it is an installed package,
  report the step `blocked` with the diagnosis in its notes.
- Never touch the record, a verdict or a gate to get past a stop. The
  protocol is *When the framework stops* in `docs/driving-a-session.md`.

## Hard rules

- State files (`docs/sessions/sessions.json`) and everything under
  `.dabbler/runs/` are written by the router only — never by hand.
  The router commits the state files it writes at the land and the close,
  and a report never names those; it names `session-plan.md` if it edits it.
- Verdicts come from the **Primary Reviewer** -- *not the author* -- and a
  disputed impasse from the **Auxiliary Reviewer** -- *not the author and
  not the primary*. A verdict the framework did not hand you does not exist.
- API keys live in env vars (`DABBLER_ANTHROPIC_API_KEY`,
  `DABBLER_OPENAI_API_KEY`, `DABBLER_GEMINI_API_KEY`), never in files; the
  same rule covers a feed PAT, which configuration names and never holds.
- The router is one command, `dabbler <verb>`: it ships inside the VSIX and
  a VS Code terminal has it on `PATH`; anywhere else run `node "<extension
  dir>/dist/dabbler.cjs" <verb>`. "command not found" is PATH, not keys.
- `cancel`, `rollback` and `close` are a person's, never yours: asked for one, say the person does it from the Work Explorer or with `dabbler session cancel` / `rollback` in a terminal, and report a step blocked only for work you cannot do.
- Code changes happen in a session: insert one into the plan for a fix
  none covers. What no session committed is unreviewed, and is listed.
- **Keep what a project is**: its target framework or JDK, its project
  format, its build tool and its test framework, exactly as found -- above
  all under `posture: maintenance`. A new file in a non-SDK `.csproj` is
  listed in it as a `Compile` or `Content` item. A target change is a plan
  the person approves, never a step's own decision.

## Writing files

**Write files with your editing tools, never with a shell heredoc**, and a
binary document -- `.docx`, `.pptx`, `.xlsx`, `.pdf` -- with document tooling.
On a Windows host the shell is usually Git Bash, and a heredoc there eats
backslashes: `\n` arrives as a newline and `\\` as one backslash, so JSON
escapes, regular expressions and Windows paths are silently corrupted on the
way to disk. Nothing fails — the file is written, and it is wrong. The same
goes for `echo` and for `printf` with a format you did not escape twice.

**Nothing may touch the working tree between a report and the
instruction that follows it**: the framework may be reviewing, testing or
committing the tree. Report, then wait for the instruction.

---

## Engine tail (GitHub Copilot)

You read this `AGENTS.md` directly. `CLAUDE.md` imports it rather than
repeating it, so this file is the one place the body exists. GitHub
Copilot loads both files at once and de-duplicates nothing, which is
exactly why only this one carries the body.

Copilot seats: declare `--model` on the first call, the one that
registers, and set the vehicle with `dabbler configure --transport
copilot-cli` when routing through the seat. If `DABBLER_TRANSPORT` is still
set in your environment, unset it: nothing reads it. Review stays
cross-provider on every transport.

<!-- dabbler:managed:end -->
