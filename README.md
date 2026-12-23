# Music Glyph Toolkit for Inkscape

A professional Inkscape extension designed to bridge the gap between visual vector editing and code-based music typesetting (like LilyPond or custom web rendering apps). 

This toolkit standardizes musical assets by applying strict mathematical coordinate translations, proportional semitone-based scaling, absolute path conversion, and direct code generation.

**Status:** 1.0.2 — complete for its scope. The SVGs it produces are made for the [Chromatic Notation Configurator](https://github.com/darndestdabbler/chromatic-notation-configurator), which imports them as noteheads and glyphs.

## Known limitations

* **Inkscape is required.** The toolkit runs only as an Inkscape extension; it has no standalone command line.
* **Text must be converted to paths.** The extension cannot read text or unconverted shapes (see [Pre-Requisites & Safety](#pre-requisites--safety)).
* **Attributes go stale after manual edits.** The `data-lilypond-*` attributes reflect the paths as of the last **Update SVG Canvas**; edit a path by hand and they are out of date until you run the extension again.
* **The tests need `inkex`.** `requirements-dev.txt` installs it from PyPI, so no Inkscape install is needed; without it, the tests that run the extension skip. See [Testing](#testing).

## Features

* **Multi-Tabbed Interface:** Choose between dedicated `Notehead` processing or `General Glyph` (Clefs, Time Signatures) formatting, with always-visible export settings below.
* **1 Semitone = 100 Units:** A standardized internal coordinate grid. If a user sets a notehead height to 2 semitones, the geometric height of the path is strictly baked to 200 units.
* **Intelligent Stem Anchoring:** Automatically attaches stems (as `<rect>` elements) to the exact visual `minY at maxX` (Top-Right) and `maxY at minX` (Bottom-Left) of the notehead curve. Stems can be repositioned in Inkscape before export.
* **Standard Stem Height:** 350 units (3.5 semitones), matching standard engraving proportions.
* **Dynamic Stem Width:** Calculated based on standard typographic rules: `max(Height/9, 20 units)`. This ensures stems are never thinner than a standard staff line, even for tall cluster chords.
* **Stemless Notehead Support:** Uncheck the "Stem placemarkers" option to process noteheads with no stems at all, for semibreves, breves, and other stemless notation.
* **Strict MCLZ Path Conversion:** Automatically normalizes messy SVG outputs (translating `S`, `Q`, `T`, `A`, `H`, `V` commands) into strictly absolute `M` (Move), `L` (Line), `C` (Cubic Bezier), and `Z` (ClosePath) coordinates.
* **LilyPond Export:** Generates a `.ly` Scheme file with `\version` header, path coordinates in semitone units (÷100), Y-axis inverted, and stem attachment point defines.
* **Export Validation:** The LilyPond exporter validates that all paths use strict M/C/L/Z commands and that noteheads are centered at the origin before exporting.

## Installation

The extension is two files, `music_glyph_toolkit.inx` and `music_glyph_toolkit.py`, copied into Inkscape's user extensions folder. You do not need to install Python or run `pip`: Inkscape brings its own Python and the `inkex` library that runs the extension.

### Install

1. **Get the two files.** Either:
   * download the release zip (`inkscape-music-glyph-toolkit-<version>.zip`) from the [Releases page](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/releases) and unzip it; `music_glyph_toolkit.inx` and `music_glyph_toolkit.py` are at the top of the zip, or
   * download the same two files from the root of this repository.
2. **Find your user extensions folder.** In Inkscape, open **Edit → Preferences → System**. The **User extensions** line shows the folder, and its **Open** button opens it. That setting is the authority on every platform. Usually it is:
   * **Windows:** `%APPDATA%\inkscape\extensions`. Type `%APPDATA%\inkscape` into the File Explorer address bar and press Enter. If there is no `extensions` folder inside, create one with that name. Inkscape from the **Microsoft Store** keeps its folder somewhere else, so use the folder that Preferences shows.
   * **macOS (Inkscape 1.x):** `~/Library/Application Support/org.inkscape.Inkscape/config/inkscape/extensions/`. In Finder, use **Go → Go to Folder…** and paste that path.
   * **Linux:** `~/.config/inkscape/extensions/`. A Flatpak or Snap Inkscape keeps its folder elsewhere, so use the folder that Preferences shows.
3. **Copy both files** into that folder, directly inside it rather than in a subfolder.
4. **Restart Inkscape.** It reads extensions only when it starts, so close every Inkscape window and open it again.
5. **Check that it loaded.** Open **Extensions → Music Typography → Music Glyph Toolkit…**. The first line of the dialog shows the version you installed, for example `Music Glyph Toolkit 1.0.2`.

### Update

1. Get the two files of the new version, as in step 1 of [Install](#install).
2. Copy both into the same user extensions folder, replacing the old ones. Replace both: a new `.inx` with an old `.py`, or the reverse, will not work.
3. Restart Inkscape.
4. Open **Extensions → Music Typography → Music Glyph Toolkit…** and check that the first line of the dialog shows the new version.

**If the old copy is still running,** the menu entry is there, but the dialog shows an older version, has no version line at all (versions before 1.0.2), or is missing a control that the [CHANGELOG](CHANGELOG.md) names. Check which folder **Edit → Preferences → System → User extensions** shows, replace both files there, and restart Inkscape.

## Pre-Requisites & Safety 

**Text and shapes must be converted to paths!**
Inkscape Python extensions do not have access to your system's typography engine. If you type the number "3" and try to run the tool, it cannot calculate the mathematical curves.
* Always select your objects and press `Ctrl+Shift+C` (Path > Object to Path) before running the toolkit.
* If you have overlapping shapes, press `Ctrl++` (Path > Union) to fuse them into a single path.
*(Note: The extension includes safety checks and will warn you via an alert box if it finds unconverted text or geometry.)*

## Usage Guide

### Mode 1: Notehead Asset Creation
1. Draw your notehead and optional hollow cutout.
2. Convert them to paths (`Ctrl+Shift+C`).
3. Open the Object Properties (`Ctrl+Shift+O`) and set the ID of the main shape to `notehead`. If you have a cutout, set its ID to `hollow`.
4. Run the extension, select the **Notehead Formatter** tab, ensure the Action is set to **Update SVG Canvas**, input the desired height in semitones, and click Apply.
5. The tool generates stem rectangles (`stem-up` and `stem-down`) automatically. You can reposition these in Inkscape before exporting. Re-running **Update SVG Canvas** keeps them where you put them, and moves and scales them with the notehead when it is recentred or given a new height. Delete one to have it regenerated at the computed position.
6. Optionally, if minims attach their stems elsewhere, draw a second pair of rectangles after this first **Update SVG Canvas** and set their IDs to `stem-minim-up` and `stem-minim-down` (draw both or neither: with only one, the tool stops and names the missing one). Later runs keep them where you drew them, move and scale them with the notehead, and include them in the guidelines and full-view bounds, and the export adds `-stem-minim-up` / `-stem-minim-down` defines.
7. For stemless noteheads (semibreves, breves, and other whole-note-style notation), uncheck **Stem placemarkers** before applying. No stem rectangles are generated, and the semitone guidelines and full-view bounds are computed from the notehead geometry alone.

### Mode 2: General Glyph (Clefs, Rests, Accidentals)
1. Draw your glyph and convert to a path. Union multiple paths if needed.
2. Run the extension, select the **General Glyph Formatter** tab, input the desired height in semitones, and click Apply.
3. The tool calculates the collective bounding box, centers everything at 0,0, and proportionally scales the drawing to the designated semitone height. 

### Mode 3: LilyPond Code Export
1. Prepare your assets on the canvas using Mode 1 or Mode 2.
2. Optionally reposition stems in Inkscape to fine-tune attachment points.
3. Re-open the extension and switch the **Action** dropdown to **Export to LilyPond (.ly)**.
4. Click Apply.
5. The extension validates the canvas (checking for forbidden path commands and proper centering), then exports. If validation fails, you'll see a descriptive error message telling you what to fix.

**Using the exported `.ly` file:** The export produces a compilable LilyPond file with Scheme path lists and stem attachment points. Each path is a list of commands, `((moveto x y) (curveto ...) ...)`; `make-path-stencil` takes them as one flat list, so `concatenate` it first. Exporting `notehead_basic.svg` defines `notehead-basic-notehead-path`, which LilyPond 2.24 and 2.26 turn into a stencil like this:

```lilypond
#(define my-notehead-stencil
   (make-path-stencil
     (concatenate notehead-basic-notehead-path)  ; the exported path list, flattened
     0.1                                         ; line thickness
     1                                           ; X scale
     1                                           ; Y scale
     #t                                          ; fill
     ))
```

Stem attachment points are exported as `(x . y)` pairs in semitone units (÷100):

```lilypond
%% Use the stem attachment points for custom stem positioning:
%% notehead-basic-notehead-stem-up   → '(x . y) for stem-up attachment
%% notehead-basic-notehead-stem-down → '(x . y) for stem-down attachment
%% notehead-basic-notehead-stem-minim-up / -stem-minim-down → the minim pair, when drawn
```

Stem rectangles (`stem-up`, `stem-down`, and the minim pair) are automatically excluded from the path export since LilyPond handles stem rendering natively.

**Units:** every exported coordinate, and every `data-lilypond-*` value, is in semitones (1 semitone = 1.0), not staff spaces. A consumer converts semitones to staff spaces by dividing by its staff's semitones per staff space, as the Configurator does from 1.0.1. On a staff with 2 semitones per staff space, for example, use X and Y scales of 0.5 in `make-path-stencil` and halve the stem attachment points.

## SVG Contract

Stem attachment points travel as `<rect>` placemarkers, read by ID; no `data-stem-*` attributes are written for them. A placemarker must be a `<rect>`: one drawn as a `<path>` (or any other shape) stops both **Update SVG Canvas** and the export with a message to draw it as a rectangle.

| Rect ID | Drawn by | Attachment point |
|---|---|---|
| `stem-up` | the tool | bottom-centre of the rect |
| `stem-down` | the tool | top-centre of the rect |
| `stem-minim-up` | you (optional, with `stem-minim-down`) | bottom-centre of the rect |
| `stem-minim-down` | you (optional, with `stem-minim-up`) | top-centre of the rect |

Points are in SVG units (1 semitone = 100, Y down). The `.ly` export writes each as a `-<rect id>` define, scaled `/100` with Y inverted.

The output never has a transform on a path, a stem rect, or any group or layer above one. **Update SVG Canvas** bakes every transform (a rotated or flipped group, a translated layer, a flipped rect) into the coordinates, so a consumer reads `d`, `x`, `y`, `width` and `height` as they are. A transformed stem rect becomes its axis-aligned bounding box.

## Guidelines

Both formatters generate horizontal semitone reference lines as SVG `<line>` elements in a dedicated Inkscape layer called **Semitone Guidelines**. The number of guidelines is computed dynamically to cover the full vertical extent of all visible elements (including stems), so large glyphs like clefs get as many lines as they need.

Each semitone is marked by a pair of abutting dashed lines — the meeting point of the two colors is the exact semitone position. The two line colors are chosen dynamically to contrast against the notehead, hollow, and stem fill/stroke colors.

Lines are labeled using the convention `semitone i`, `semitone i + 1`, `semitone i - 1`, etc., where `i` is the glyph center. The center line is at SVG y=0, with each semitone spaced at 100 SVG units.

| Example lines | SVG Y | ID pattern |
|---|---|---|
| semitone i + N | −N×100 | `guideline-semi-iplusN` |
| semitone i | 0 | `guideline-semi-i` |
| semitone i − N | +N×100 | `guideline-semi-iminusN` |

The guidelines layer can be toggled on/off via the **Show semitone guidelines** checkbox in the extension UI, or by toggling layer visibility in Inkscape's Layers panel.

## LilyPond Path Data Attributes

When the **Include LilyPond path data** checkbox is enabled (the default), the extension embeds pre-baked LilyPond Scheme path strings as `data-` attributes on SVG elements during the "Update SVG Canvas" action. This allows consuming applications (like the Chromatic Configurator) to import shapes without performing any path conversion.

### Attributes

| Attribute | Element | Formatter | Description |
|-----------|---------|-----------|-------------|
| `data-lilypond-notehead` | `#notehead` | Notehead | LilyPond path for the main notehead shape |
| `data-lilypond-hollow` | `#hollow` | Notehead | LilyPond path for the hollow cutout (if present) |
| `data-lilypond-glyph` | Each path | General Glyph | LilyPond path for each glyph path element |

### Format

Each attribute value is a complete LilyPond path string in wrapped Scheme list format:

```scheme
'(
    (moveto 0.8 0.0)
    (curveto 0.8 -0.56 0.44 -1.0 0.0 -1.0)
    (curveto -0.44 -1.0 -0.8 -0.56 -0.8 0.0)
    (curveto -0.8 0.56 -0.44 1.0 0.0 1.0)
    (curveto 0.44 1.0 0.8 0.56 0.8 0.0)
    (closepath))
```

Coordinates are in semitone units (÷100 from SVG units: 1 semitone = 1.0) with Y-axis inverted (SVG Y-down → LilyPond Y-up). This is the same transformation applied by the `format_scheme` function and the LilyPond export.

### When They're Generated

The attributes are set during **Update SVG Canvas**, after MCLZ path normalization. This ensures the embedded LilyPond data always reflects the final normalized path.

If you manually edit paths in Inkscape after running the extension, the `data-lilypond-*` attributes will be stale until you re-run the extension. This matches the existing two-phase workflow (process → adjust → re-process → export).

### Disabling

Uncheck **Include LilyPond path data** in the extension settings to suppress these attributes. This also removes any stale attributes from previous runs. Users who don't use the Configurator or other consuming applications may prefer this to keep their SVG output cleaner.

### Usage by Consuming Applications

A consuming application can read the attribute value and emit it directly into a LilyPond `#(define ...)` block:

```javascript
const noteheadElem = svgDoc.querySelector('#notehead');
const lilypondPath = noteheadElem.getAttribute('data-lilypond-notehead');
// lilypondPath is ready to embed: #(define my-path <value>)
```

When the attribute is absent (checkbox was unchecked, or SVG predates this feature), the application should fall back to converting the SVG `d` attribute manually.

## Viewport

The SVG root element's `width`, `height`, and `viewBox` are set to exactly match the target notehead/glyph dimensions with no margin. The viewBox is centered at the origin:

```
width  = tnh × (notehead_width / notehead_height)
height = tnh
viewBox = "-width/2 -height/2 width height"
```

This tight fit simplifies scaling and positioning in consuming applications (e.g., JavaScript renderers).

### Full View

A `<view>` element with `id="full-view"` is also added to the SVG. Its `viewBox` encompasses all objects including stems, so a consuming program can optionally display the complete glyph with stems by referencing the SVG with `#full-view`:

```html
<img src="notehead.svg#full-view" />
```

In glyph mode (no stems), the full view matches the main viewBox.

## Architecture

The path normalization pipeline has three stages:

```
parse_and_normalize(d_str)  →  List[Tuple[str, List[float]]]
                                       ↓
                          ┌────────────┴────────────┐
                          ↓                         ↓
             format_svg_d(commands)       format_scheme(commands)
               → SVG d attribute            → LilyPond Scheme
```

`parse_and_normalize` is the core engine. It tokenizes the SVG `d` string, converts all commands to absolute coordinates, and reduces everything to M/C/L/Z. The two formatters are trivial serializers that consume the same structured output — `format_svg_d` for writing back to SVG, and `format_scheme` for LilyPond export (with /100 scaling and Y-axis inversion).

The extension has two operating modes controlled by the always-visible **Action** dropdown:

* **Update SVG Canvas** — Runs the selected formatter tab (Notehead or Glyph), then applies MCLZ normalization.
* **Export to LilyPond** — Skips all processing, validates the canvas state, and exports to a `.ly` file. This decoupling allows you to manually adjust stems and other elements between processing and export.

## Testing

The test suite has three tiers:

**Tier 1 — Unit tests** (`test_music_glyph_toolkit.py`): pure pytest tests covering every SVG command type, edge cases, all three pipeline functions, semitone parsing, and `data-lilypond-*` attribute format verification. No Inkscape required.

```bash
python -m pytest test_music_glyph_toolkit.py -v
```

**Tier 2 — Integration tests** (`test_integration.py`): Uses `inkex.tester` to run the full extension on the fixture SVGs in `tests/` and compare the output with frozen references in `tests/refs/`. Runs on `inkex` from PyPI, with no Inkscape install; skips only when `inkex` is not installed. `tests/README.md` gives the command that regenerates the references.

**Tier 3 — LilyPond export verification** (same file): Runs Update and then the real LilyPond export, and checks the `.ly` it writes (`\version` header, path defines, stem attachment points with ÷100 scaling and Y inversion) and the `data-lilypond-*` attributes Update writes.

```bash
python -m pytest test_integration.py -v -k "LilyPond or Forbidden"
```

From the repository root, `python -m pytest` runs both files (install `pytest` with `python -m pip install -r requirements-dev.txt`).

See `tests/README.md` for full setup instructions.

## License

This project's own original code is dedicated to the public domain under
the [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
license — see the [`LICENSE`](LICENSE) file for the full legal text. To the
extent possible under law, the author has waived all copyright and related
or neighboring rights to this work.

**Dependency note:** this extension is built on Inkscape's `inkex` Python
library (`import inkex`), which is licensed **GPL v2+**. That dependency's
own license is unaffected by this project's CC0 dedication — `inkex` and
Inkscape itself remain GPL v2+, obtained separately by anyone running this
extension. If this extension is ever bundled/redistributed together with
`inkex` or Inkscape itself (rather than published as a standalone script
that a user drops into their own existing Inkscape install), that combined
distribution would need to satisfy GPL v2+'s terms — check this before any
such bundling.
