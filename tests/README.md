# Music Glyph Toolkit — Test Suite

## Structure

```
test_music_glyph_toolkit.py      ← Tier 1 unit tests (no Inkscape needed)
test_integration.py              ← Tier 2 (inkex.tester) + Tier 3 (LilyPond export)
music_glyph_toolkit.py           ← The extension under test
music_glyph_toolkit_notehead.inx ← Its Notehead Formatter dialog
music_glyph_toolkit_glyph.inx    ← Its General Glyph Formatter dialog
requirements-dev.txt             ← Test dependencies (pytest, inkex)
tests/
├── README.md                    ← You are here
├── notehead_basic.svg           Simple elliptical notehead (MCLZ-clean)
├── notehead_hollow.svg          Notehead + hollow cutout
├── notehead_arcs.svg            Notehead using arc commands (A→C)
├── notehead_minim.svg           Centred notehead + minim stem pair (rects)
├── notehead_for_export.svg      Pre-normalized, with legacy <path> stems
├── glyph_mixed_commands.svg     Treble-clef-like shape: S, Q, T, H, V, A, rel
├── glyph_multipath.svg          Multi-path glyph with chained S (Bug 1)
├── diamond_unformatted.svg      Diamond + hollow as Inkscape saves it (m/l/z, layer transform)
├── diamond_formatted.svg        The same diamond as 1.1.0 formats it (stem-up, stem-down)
├── oval_split_hollow_stem_middle.svg  The operator's oval, hand-placed middle stem-up/stem-down
├── heart_left_stem_middle.svg   The operator's heart, hand-placed middle stem-up/stem-down
└── refs/                        ← Frozen Tier 2 reference outputs (*.out)
```

## Running the Tests

All commands run from the repository root. Every tier uses the real `inkex`
from PyPI (in `requirements-dev.txt`), so none needs an Inkscape install.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest              # all three tiers
```

### Tier 1: Unit Tests (no Inkscape)

```bash
python -m pytest test_music_glyph_toolkit.py -v
```

Covers `parse_and_normalize` (every SVG command type and its edge cases),
`format_svg_d`, `format_scheme`, `arc_to_curves`, `quadratic_to_cubic`,
path extreme points, `parse_semitones`, and the `data-lilypond-*` attribute
format. It covers the stem geometry: `centre_line_crossings` (a curve, a
straight edge, the heart's cleft, a line that misses), `middle_stem_ends`,
`stem_place_from_position` at its boundary, and `check_stem_choice`,
`unnamed_pair_renames` and `stem_name_disagreement` with each stop and
message. It also runs the `MusicGlyphToolkit` extension itself on these
fixtures, re-running it on its own output to check that Update keeps the
drawing intact: the four named stems read like the unnamed pair, the ids
each **Stems to place** choice generates, the rename to each place, a
dragged stem's message, and two Applies byte for byte equal for every
**Stems to place** and **This file's stem-up and stem-down are** choice.
`TestCheckGlyphSvg` keeps and breaks each rule of format 1
(`docs/glyph-svg-format.md`) on the formatter's own output and checks the
line the check prints for it; `TestStrictMclz`, `TestParseSchemePath` and
`TestSchemeDisagreement` test its helpers, and `TestCheckFile` and
`TestCheckMain` the `--check` command: a file it cannot read, exit 0 and
silent, exit 1 with one line per fault, exit 2 for a wrong call, and the
file unchanged. Uses the real `inkex` from PyPI (in `requirements-dev.txt`),
so it needs no Inkscape install.

### Tier 3: LilyPond Export

```bash
python -m pytest test_integration.py -v -k "LilyPond or OneApply or DialogCombinations or NamedStemDefines or Rename"
```

Runs the extension itself: Apply on `notehead_minim.svg` with **Also export
to LilyPond (.ly)** ticked, reading the `.ly` it writes (the `\version` line and
header, one path define for the notehead and none for the stems, and each
stem define equal to its rect's attachment point ÷100 with Y inverted). It
also reads the `data-lilypond-*` attributes Update writes in each mode,
and checks `format_scheme` on fixture paths: exact Y inversion, ÷100
scaling, valid keywords and argument counts. `TestDialogCombinations` runs
every combination of formatter, export, guidelines and LilyPond data on
`diamond_unformatted.svg` and on its formatted result: Apply never aborts,
leaves the notehead centred with strict M/C/L/Z paths, writes a `.ly`
exactly when export is ticked, a repeat changes nothing, and the check finds no
fault in what it wrote, for every choice of **Stems to place**. `TestNamedStemDefines` checks the named defines and their order,
and that an unnamed file's `.ly` is as 1.1.0 wrote it. `TestRenameTheOperatorsMiddlePairs`
renames the hand-placed pairs of the operator's oval and heart to middle stems, unmoved to
the last digit, and checks the message when they are named for the side instead. The tests that run the
extension skip when `inkex` is not installed.

### Tier 2: Integration Tests

```bash
python -m pytest test_integration.py -v -k "not LilyPond and not OneApply and not DialogCombinations and not NamedStemDefines and not Rename"
```

These subclass `inkex.tester.TestCase` with `ComparisonMixin`: each runs the
full extension on an input fixture and compares the output SVG with its
frozen reference in `tests/refs/`, one `.out` file per fixture and argument
set, named by `inkex.tester`. A missing reference fails the test. The notehead
references from before 1.2.0 run with `--stem_places=unnamed`, and keep their
bytes. `diamond_unformatted.svg` has one reference for each **Stems to place**
choice; `diamond_formatted.svg` has four, for *One unnamed pair* and for each
place its `stem-up` and `stem-down` can be named. The *One unnamed pair*
reference is empty, because `inkex` writes nothing when Apply changes nothing.
`inkex.tester` fails a run that writes a message, so the disagreement message is
tested in Tier 1 and Tier 3, not here. `TestCheckPassesEveryReference` runs the
check on every non-empty reference, and each one keeps format 1. `TestExamples`
runs each command in `examples/README.md`, as written but for its `--output`,
compares what it writes byte for byte with the example's formatted file, and
runs the check on that file. `TestReadmeCommandLine` runs every command in the
README's *From the command line* section from the repository root, as written
but for the files it writes, which go to a temporary folder; each exits with 0,
and each SVG it writes keeps format 1. It also checks that the faults the
section shows for a drawing are the ones the check prints. They skip,
as a single placeholder test, only when `inkex` is not importable.

**Regenerating references** (after an intended change to the output):

```bash
EXPORT_COMPARE=3 python -m pytest -q test_integration.py   # overwrite every reference
EXPORT_COMPARE=2 python -m pytest -q test_integration.py   # write only the missing ones
```

A run that writes a reference reports that test as failed. Inspect the diff
of `tests/refs/`, then run the suite again without `EXPORT_COMPARE`: that
run must pass.

## Fixture Design

| Fixture | Commands Exercised | Extension Mode |
|---|---|---|
| `notehead_basic.svg` | M, C, Z (already clean) | Notehead formatter |
| `notehead_hollow.svg` | M, C, Z (two paths) | Notehead + hollow |
| `notehead_arcs.svg` | A (two arcs forming ellipse) | Notehead + A→C |
| `notehead_minim.svg` | M, C, Z + minim stem rects | Notehead + minim pair; LilyPond export |
| `notehead_for_export.svg` | M, C, Z + `<path>` stems | Apply refuses path stems; `format_scheme` |
| `glyph_mixed_commands.svg` | S, Q, T, H, V, h, v, a, l | Glyph formatter |
| `glyph_multipath.svg` | L, S chained implicit (Bug 1) | Multi-path glyph |
| `diamond_unformatted.svg` | m, implicit l, z + layer `translate` | Every dialog combination, unformatted and formatted; each Stems to place |
| `diamond_formatted.svg` | M, L, Z + `stem-up`, `stem-down` | A file from before 1.2.0: kept unnamed, or renamed to a place |
| `oval_split_hollow_stem_middle.svg` | M, C, L, Z + hand-placed middle pair | Rename to middle stems, unmoved; the message when named side |
| `heart_left_stem_middle.svg` | M, C, L, Z + hand-placed middle pair | The same, on the heart's cleft |
