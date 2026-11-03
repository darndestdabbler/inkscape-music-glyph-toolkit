# Music Glyph Toolkit — Test Suite

## Structure

```
test_music_glyph_toolkit.py      ← Tier 1 unit tests (no Inkscape needed)
test_integration.py              ← Tier 2 (inkex.tester) + Tier 3 (LilyPond export)
music_glyph_toolkit.py           ← The extension under test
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
format. It also runs the `MusicGlyphToolkit` extension itself on these
fixtures, re-running it on its own output to check that Update keeps the
drawing intact. Uses the real `inkex` from PyPI (in `requirements-dev.txt`),
so it needs no Inkscape install.

### Tier 3: LilyPond Export

```bash
python -m pytest test_integration.py -v -k "LilyPond or Forbidden"
```

Runs the extension itself: Update on `notehead_minim.svg`, then the real
LilyPond export, reading the `.ly` it writes (the `\version` line and
header, one path define for the notehead and none for the stems, and each
stem define equal to its rect's attachment point ÷100 with Y inverted). It
also reads the `data-lilypond-*` attributes Update writes in each mode,
and checks `format_scheme` on fixture paths: exact Y inversion, ÷100
scaling, valid keywords and argument counts. The tests that run the
extension skip when `inkex` is not installed.

### Tier 2: Integration Tests

```bash
python -m pytest test_integration.py -v -k "not LilyPond and not Forbidden"
```

These subclass `inkex.tester.TestCase` with `ComparisonMixin`: each runs the
full extension on an input fixture and compares the output SVG with its
frozen reference in `tests/refs/`, one `.out` file per fixture and argument
set, named by `inkex.tester`. A missing reference fails the test. They skip,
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
| `notehead_for_export.svg` | M, C, Z + `<path>` stems | Export refuses path stems; `format_scheme` |
| `glyph_mixed_commands.svg` | S, Q, T, H, V, h, v, a, l | Glyph formatter |
| `glyph_multipath.svg` | L, S chained implicit (Bug 1) | Multi-path glyph |
