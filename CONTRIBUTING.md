# Contributing to the Music Glyph Toolkit

Thank you for looking. This page says how to set the toolkit up, how to run
and add its tests, how the maintainer would have the work done, and how a
pull request from outside is taken.

- [Where to ask, and where to report](#where-to-ask-and-where-to-report)
- [The licence: CC0 1.0](#the-licence-cc0-10)
- [Setting up](#setting-up)
- [Running the tests](#running-the-tests)
- [Adding a test](#adding-a-test)
- [How the maintainer would have the work done](#how-the-maintainer-would-have-the-work-done)
- [A pull request from outside](#a-pull-request-from-outside)

## Where to ask, and where to report

- **A question**, or help getting started: open a thread in
  [Discussions](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/discussions).
- **A fault**, or an idea for the toolkit: open an
  [issue](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/issues/new/choose).
  A fault says which Inkscape version, which file, and what happened.
- **A security fault**: report it privately, as [`SECURITY.md`](SECURITY.md)
  says, not in a public issue.

Everyone taking part keeps the [Code of Conduct](CODE_OF_CONDUCT.md).

## The licence: CC0 1.0

The toolkit is dedicated to the public domain under
[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
(see [`LICENSE`](LICENSE)). So:

- **A contribution is given to the public domain.** By opening a pull
  request you dedicate your change under CC0 1.0 as well, and waive your
  copyright in it to the extent the law allows.
- **Anyone may clone the code and build something else from it**, in this
  repository's direction or another, with no permission asked and none
  needed. A fork does not have to come back here.

The `inkex` library the extension imports is GPL v2+, and that is
unaffected: see the *Dependency note* in the [README](README.md#license).

## Setting up

You need Python 3 and git. Inkscape is not needed to run the tests:
`requirements-dev.txt` installs `pytest` and the `inkex` library from PyPI.

```bash
git clone https://github.com/darndestdabbler/inkscape-music-glyph-toolkit.git
cd inkscape-music-glyph-toolkit
python -m pip install -r requirements-dev.txt
```

To try a change in Inkscape itself, copy the three extension files into
your user extensions folder, as the [README](README.md#installation) says,
and restart Inkscape. To try it without Inkscape, use the command line the
README describes under [From the command line](README.md#from-the-command-line).

## Running the tests

The suites are named in [`dabbler.yaml`](dabbler.yaml) under
`testing.suites`, and the [CI workflow](.github/workflows/tests.yml) runs
each of them, with the same commands, on every pull request and every push
to `main`. From the root of the repository:

| Suite | What it covers | Command |
|---|---|---|
| `toolkit-unit` | Tier 1: the path pipeline, the formatters and the check, with no Inkscape | `python -X utf8 -m pytest -q test_music_glyph_toolkit.py` |
| `toolkit-integration` | Tiers 2 and 3: the whole extension on the fixtures in `tests/`, against the references in `tests/refs/`, and the `.ly` export | `python -m pytest -q test_integration.py` |
| `release-script` | the script that puts a release on GitHub | `python -X utf8 -m pytest -q tools/test_github_release.py` |
| `tutorial-pictures` | the tutorial's pictures, held to the drawings in `examples/` | `python -X utf8 -m pytest -q tools/test_tutorial_pictures.py` |
| `ci-workflow` | the CI workflow, held to the suites in `dabbler.yaml` | `python -X utf8 -m pytest -q tools/test_ci_workflow.py` |

A pull request passes all of them. [`tests/README.md`](tests/README.md)
says how to regenerate the Tier 2 references when a change to the output
is meant.

## Adding a test

A file's tests are in the test file named after it:

- `music_glyph_toolkit.py` is tested by `test_music_glyph_toolkit.py`
  (and, for the whole extension run end to end, `test_integration.py`).
- `tools/github_release.py` is tested by `tools/test_github_release.py`,
  and `tools/tutorial_pictures.py` by `tools/test_tutorial_pictures.py`.

A new function gets a test there named after it; a changed one has its
tests updated; a removed one takes its tests with it. A new source file
gets a test file named after it, and a suite for it in `dabbler.yaml`, and
the same command in the CI workflow, which a test holds to `dabbler.yaml`.
A new SVG fixture goes in `tests/`, and is listed in `tests/README.md`.

## How the maintainer would have the work done

The maintainer **strongly prefers** that a contributor work with
[dabbler-ai-orchestration](https://github.com/darndestdabbler/dabbler-ai-orchestration),
or with something equivalent. Equivalent means anything that ensures three
things:

1. **All work is cross-verified by another AI agent**, one that did not
   write it.
2. **All work is covered by automated tests.**
3. **All work is sufficiently documented**, for the person who uses the
   toolkit and for the next person who changes it.

This repository is already set up for dabbler-ai-orchestration:
[`AGENTS.md`](AGENTS.md) instructs the AI that runs a session,
[`dabbler.yaml`](dabbler.yaml) declares the test suites, and
[`docs/sessions/`](docs/sessions/) holds the session plan and the record
of every session so far.

It is a strong preference and **not a condition**: a pull request made
another way is still read. The maintainer is happy to help any developer
get started with dabbler-ai-orchestration; ask in
[Discussions](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/discussions).

## A pull request from outside

1. **Open it against `main`.** The pull request template asks how the
   change was cross-verified, which tests cover it, and what documents it.
2. **CI runs the suites** on it. A failing suite is fixed in the pull
   request.
3. **The maintainer reviews it, and merges it between sessions**, never in
   the middle of one.
4. **A change too large to review in one reading is asked for in parts**,
   each its own pull request that can be read, tested and merged alone.

A change that alters what the extension does also says so in
[`CHANGELOG.md`](CHANGELOG.md), and in the README or the page of
[`docs/`](docs/) that describes it.
