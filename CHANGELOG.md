# Changelog

## 1.0.2

- The first line of the dialog shows the version that is loaded, for
  example `Music Glyph Toolkit 1.0.2`. A test checks that it matches
  `version.json`, so a release cannot ship a stale label.
- README: **Installation** is rewritten as **Install** and **Update**.
  They cover where to get the two files (the release zip or the
  repository root), how to find and create the user extensions folder on
  each platform, and why **Edit → Preferences → System → User
  extensions** is the authority (including for a Microsoft Store
  Inkscape). They also say that no Python or `pip` is needed, that
  Inkscape must be restarted, how to check the version line, and how to
  recognise a stale copy.

## 1.0.1

Fixes from the whole-repository audit of 2026-11-02.

### Update SVG Canvas

- Update no longer clears or recreates the drawing when the current layer,
  or the notehead, is in the Semitone Guidelines layer; it rebuilds only
  the guidelines.
- A re-run keeps `stem-up`, `stem-down` and the minim pair where you put
  them, and moves and scales them with the notehead when it is recentred or
  given a new height.
- Switching a file between Notehead and General Glyph mode removes the
  other mode's `data-*` attributes and stem rects.
- Transforms on paths, stem rects, groups and layers (including Inkscape's
  flipped rects) are baked into the coordinates; the output carries none.
- Compact arc flags (`A 50 50 0 10100 0`) parse correctly; a bad flag stops
  with a message instead of dropping the arc.
- A stem placemarker drawn as anything but a `<rect>` stops Update and the
  export with a message to draw it as a rectangle.
- The **Convert all paths to strict absolute MCLZ** checkbox is removed: it
  never took effect, and Update always normalises.

### LilyPond export

- The `.ly` file is written as UTF-8, so a non-ASCII document name exports
  instead of failing; a name with no ASCII letters or digits exports as
  `music-glyph.ly`. A failed export leaves no file behind.
- Control characters and newlines in the document name are removed before
  it goes into the header comment.
- The header's usage comment and the README example now show the
  `make-path-stencil` call LilyPond 2.24 and 2.26 accept:
  `(make-path-stencil (concatenate <name>-path) 0.1 1 1 #t)`.
- Exported coordinates are described as semitone units (÷100), which they
  are, not staff-space units. Divide by your staff's semitones per staff
  space to get staff spaces.

### Documentation and tests

- README: the macOS extensions folder for Inkscape 1.x, and a pointer to
  Edit > Preferences > System > User extensions.
- §7 of `docs/CNB-LY-EXPORT-SPEC-v1_2.md` lists what the toolkit actually
  writes.
- The tests run the extension itself; the Tier 2 comparisons run against
  references frozen with `inkex` from PyPI, and a test compiles the README
  example with LilyPond when it is on `PATH`.
- The release zip leaves out the development tooling and session records.

## 1.0.0 — 2026-10-30

First release.

- Notehead Formatter: centres the notehead at the origin, scales it to a
  height in semitones (1 semitone = 100 units), and places `stem-up` and
  `stem-down` placemarker rects; stemless noteheads by unchecking
  **Stem placemarkers**; an optional user-drawn minim stem pair.
- General Glyph Formatter for clefs, rests, accidentals and other glyphs.
- Every path normalised to absolute M/C/L/Z.
- Semitone guidelines layer, a tight viewBox and a `full-view` view.
- `data-lilypond-*` attributes carrying ready-made LilyPond path lists.
- Export to a LilyPond `.ly` file with path defines and stem attachment
  points, after validating the canvas.
