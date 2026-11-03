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
├── notehead_for_export.svg      Pre-normalized, with stems (LilyPond export)
├── glyph_mixed_commands.svg     Treble-clef-like shape: S, Q, T, H, V, A, rel
├── glyph_multipath.svg          Multi-path glyph with chained S (Bug 1)
└── expected/                    ← Frozen Tier 2 reference outputs (not yet created)
```

## Running the Tests

All commands run from the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest              # both test files; Tier 2 reported as skipped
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

### Tier 3: LilyPond Export (no Inkscape)

```bash
python -m pytest test_integration.py -v -k "LilyPond"
```

Runs string-level tests on Scheme output: balanced parens, valid keywords,
÷100 scaling, Y-inversion, stem exclusion, header format. Parses fixture
SVGs directly — no Inkscape needed.

### Tier 2: Integration Tests (requires inkex and frozen references)

```bash
python -m pytest test_integration.py -v -k "not LilyPond"
```

These use `inkex.tester.ComparisonMixin` to run the full extension on input
fixtures and compare against frozen reference SVGs. They run only when
`inkex` is importable **and** `tests/expected/` holds references; otherwise
a single placeholder test skips and names the condition that failed.

**Freezing references:**

1. Open each fixture SVG in `tests/` in Inkscape
2. Run the extension with the parameters shown in `test_integration.py`
3. Visually verify the output is correct
4. Save the result to `tests/expected/` with a matching filename
5. Re-run Tier 2 — it now runs instead of skipping

If your `inkex` version supports `--create-references`, you can auto-generate
the expected files, then inspect them before committing.

## Fixture Design

| Fixture | Commands Exercised | Extension Mode |
|---|---|---|
| `notehead_basic.svg` | M, C, Z (already clean) | Notehead formatter |
| `notehead_hollow.svg` | M, C, Z (two paths) | Notehead + hollow |
| `notehead_arcs.svg` | A (two arcs forming ellipse) | Notehead + A→C |
| `notehead_for_export.svg` | M, C, Z + stems | LilyPond export |
| `glyph_mixed_commands.svg` | S, Q, T, H, V, h, v, a, l | Glyph formatter |
| `glyph_multipath.svg` | L, S chained implicit (Bug 1) | Multi-path glyph |
