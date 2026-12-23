# Changelog

## 1.2.0

### Side stems and middle stems, named

- A stem's place, at the side of the notehead or in its middle, is a choice
  within a notation, so one notehead file now carries both. The Notehead
  Formatter names the stems it places for their place: `stem-up-side`,
  `stem-down-side`, `stem-up-middle` and `stem-down-middle`.
  - Side stems go where `stem-up` and `stem-down` always went.
  - Middle stems are centred on x = 0. Their ends meet the outline across
    the stem's width, so both corners touch the notehead.
- Two new controls under **Stem placemarkers**:
  - **Stems to place:** *Side and middle* (the default), *Side only*,
    *Middle only*, or *One unnamed pair (stem-up, stem-down)*, which is the
    toolkit before 1.2.0. Only the stems the file lacks are generated, and
    a whole pair of a place not chosen is left alone.
  - **This file's stem-up and stem-down are:** *Stop and ask* (the
    default), *Side stems* or *Middle stems*. With a place, Apply gives the
    file's `stem-up` and `stem-down` that place's names, each rect where it
    is.
- A stem whose position disagrees with its name, such as a side stem
  dragged to the centre line, draws a message naming the rect and both
  readings. The canvas is formatted all the same, and nothing is renamed
  or moved.
- Apply stops, changing nothing, and names the rect and the fix:
  - on a named pair with one rect, whose place is not to be placed;
  - on `stem-up` or `stem-down` with a named place chosen and **This
    file's stem-up and stem-down are** at *Stop and ask*;
  - on named stems with *One unnamed pair* chosen;
  - on a minim pair in a file whose stems are, or are about to be, named.
    The minim pair goes with the unnamed pair only.
- The `.ly` export writes one define for each stem rect, named from its
  id, in the order side up, side down, middle up, middle down. With *One
  unnamed pair*, it writes `-stem-up`, `-stem-down` and the minim pair, as
  before.
- **The Configurator reads the named stems from 1.5.0.** Until 1.5.0 is
  released, choose *One unnamed pair (stem-up, stem-down)*: it writes the
  file every Configurator reads. A file formatted that way formats and
  exports as it did in 1.1.0, byte for byte.

### Turning a file from before 1.2.0 into one with four stems

1. Open it in Inkscape and choose **Extensions › Music Typography ›
   Notehead Formatter…**.
2. Set **This file's stem-up and stem-down are** to the place its pair is
   in: *Middle stems* for a pair dragged to the middle by hand, *Side
   stems* for one where the toolkit put it.
3. Leave **Stems to place** at *Side and middle*, and click **Apply**. The
   pair takes that place's names, unmoved, and the other pair is
   generated. If you chose the wrong place, the message says so.

## 1.1.0

### Two menu entries, one action

- **Extensions › Music Typography** now has two entries, **Notehead
  Formatter** and **General Glyph Formatter**, in place of the one dialog
  with tabs. They are two dialog files, `music_glyph_toolkit_notehead.inx`
  and `music_glyph_toolkit_glyph.inx`, sharing `music_glyph_toolkit.py`.
  Each dialog shows only its own settings, so the tab that happened to be
  open no longer decides what runs.
- **Updating from 1.0.x:** delete the old `music_glyph_toolkit.inx` from
  your user extensions folder, as well as copying the three new files.
- The **Action** menu is gone. **Apply** always formats the canvas. A new
  tick box, **Also export to LilyPond (.ly)**, also writes the `.ly` from
  the canvas that Apply has just formatted, and a new field, **LilyPond
  file (blank: Desktop)**, chooses where it goes.
  - Exporting a drawing that has never been formatted now works: it is
    formatted first, in the same Apply.
  - On success, Inkscape keeps the formatted canvas and shows a message
    naming the file. If anything stops the run, neither the canvas nor
    any `.ly` changes.
- The export's own validation, with its "run the formatter first"
  messages, is gone: the export always follows a format, so it could no
  longer fail.
- The General Glyph Formatter no longer writes stem attachment defines.

### Applying again changes nothing

- A second Apply used to move the document width, the `viewBox`, the
  guidelines and the generated stems by 0.001 on drawings with arcs, and on
  glyphs. The first run measured the drawing before rounding it. The paths
  are now rounded before they are measured, and a test checks that two
  Applies give the same file byte for byte.

### Releases

- The release zip is named from `version.json`
  (`inkscape-music-glyph-toolkit-1.1.0.zip`), and a release session
  uploads it to the GitHub Releases page. 1.1.0 is the first release
  there; 1.0.2's zip was misnamed `…-1.0.1.zip` and was never uploaded.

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
