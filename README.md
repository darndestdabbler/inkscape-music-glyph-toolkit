# Music Glyph Toolkit for Inkscape

An Inkscape extension that turns a drawn notehead, clef, rest or accidental into an SVG file a music program can use. It centres the drawing, scales it to a height in semitones (1 semitone = 100 units), rewrites every path as absolute `M`, `L`, `C` and `Z` commands, marks where the stems attach, and can write the same shapes as LilyPond code.

**Two ways to use it:**

* **In Inkscape,** by a person: draw the shape and click **Apply** in the extension's dialog. Start with the [tutorial](docs/tutorial.md), your first notehead from an empty document.
* **From the command line,** by a person with many files, a script, or an AI that writes the SVG as text: the same formatters, and a check that says whether a file is right, with no Inkscape open. See [Using the toolkit with an AI](docs/using-with-ai.md) and [From the command line](#from-the-command-line).

**Its three companions,** each in its own repository:

| Tool | What it does with this one's files |
|---|---|
| [Chromatic Notation Configurator](https://github.com/darndestdabbler/chromatic-notation-configurator) | designs a notation in the browser, and imports these files as its noteheads and clefs |
| [LilyPond Chromatic Notation Base](https://github.com/darndestdabbler/lilypond-chromatic-notation-base) | the engine: engraves scores in the notation the Configurator exports, with these shapes |
| [Chromatic Notation Trainer](https://github.com/darndestdabbler/chromatic-notation-trainer) | teaches a student to play from a notation the Configurator made, on their own instrument: each bar is heard and then played, with the fingering shown on a picture of the instrument |

[Make your own notation and lessons](https://notationtrainer.darndestdabbler.org/guide/make-your-own.html), on the Trainer's site, takes you through the four tools in order.

**Status:** 1.3.0 — complete for its scope. The files it writes keep [format 1](docs/glyph-svg-format.md).

## Known limitations

* **Text must be converted to paths.** The extension cannot read text or unconverted shapes (see [Pre-Requisites & Safety](#pre-requisites--safety)).
* **Attributes go stale after manual edits.** The `data-lilypond-*` attributes reflect the paths as of the last **Apply**; edit a path by hand and they are out of date until you run the extension again.
* **The tests need `inkex`.** `requirements-dev.txt` installs it from PyPI, so no Inkscape install is needed; without it, the tests that run the extension skip. See [Testing](#testing).

## Features

* **Two Menu Entries:** **Notehead Formatter** for noteheads, and **General Glyph Formatter** for clefs, rests, accidentals and time signatures. Each dialog shows only its own settings.
* **One Action:** **Apply** always formats the canvas, and applying again is safe. Tick **Also export to LilyPond (.ly)** and the same Apply also writes the `.ly`.
* **1 Semitone = 100 Units:** A standardized internal coordinate grid. If a user sets a notehead height to 2 semitones, the geometric height of the path is strictly baked to 200 units.
* **Side and Middle Stems, Named:** a notehead file carries stems in both places a notation may choose, each named for its place: `stem-up-side`, `stem-down-side`, `stem-up-middle` and `stem-down-middle`. **Stems to place** chooses which the tool generates; *One unnamed pair (stem-up, stem-down)* writes the file the toolkit wrote before 1.2.0. A stem whose position disagrees with its name draws a message, and nothing is renamed or moved.
* **Intelligent Stem Anchoring:** side stems (as `<rect>` elements) attach to the exact visual `minY at maxX` (Top-Right) and `maxY at minX` (Bottom-Left) of the notehead curve. Middle stems are centred on x = 0, and meet the outline across their width: the up stem's bottom on the lowest point of the outline's top edge under it, the down stem's top on the highest point of its bottom edge, so both of a stem's corners touch the notehead. Stems can be repositioned in Inkscape before export.
* **Standard Stem Height:** 350 units (3.5 semitones), matching standard engraving proportions.
* **Dynamic Stem Width:** Calculated based on standard typographic rules: `max(Height/9, 20 units)`. This ensures stems are never thinner than a standard staff line, even for tall cluster chords.
* **Stemless Notehead Support:** Uncheck the "Stem placemarkers" option to process noteheads with no stems at all, for semibreves, breves, and other stemless notation.
* **Strict MCLZ Path Conversion:** Automatically normalizes messy SVG outputs (translating `S`, `Q`, `T`, `A`, `H`, `V` commands) into strictly absolute `M` (Move), `L` (Line), `C` (Cubic Bezier), and `Z` (ClosePath) coordinates.
* **LilyPond Export:** Generates a `.ly` Scheme file with `\version` header, path coordinates in semitone units (÷100), Y-axis inverted, and a stem attachment point define for each stem rect. It is written from the canvas the same Apply has just formatted, so it never needs a separate validation step.

## Installation

The extension is three files: `music_glyph_toolkit_notehead.inx`, `music_glyph_toolkit_glyph.inx` and `music_glyph_toolkit.py`. You copy them into Inkscape's user extensions folder. You do not need to install Python or run `pip`: Inkscape brings its own Python and the `inkex` library that runs the extension.

### Install

1. **Get the three files.** Download the release zip (`inkscape-music-glyph-toolkit-<version>.zip`) from the [Releases page](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/releases) and unzip it. The three files are at the top of the zip. Or download them from the root of this repository.
2. **Find your user extensions folder.** In Inkscape, open **Edit → Preferences → System**. The **User extensions** line shows the folder, and its **Open** button opens it. That setting is the authority on every platform. Usually it is:
   * **Windows:** `%APPDATA%\inkscape\extensions`. Type `%APPDATA%\inkscape` into the File Explorer address bar and press Enter. If there is no `extensions` folder inside, create one with that name. Inkscape from the **Microsoft Store** keeps its folder somewhere else, so use the folder that Preferences shows.
   * **macOS (Inkscape 1.x):** `~/Library/Application Support/org.inkscape.Inkscape/config/inkscape/extensions/`. In Finder, use **Go → Go to Folder…** and paste that path.
   * **Linux:** `~/.config/inkscape/extensions/`. A Flatpak or Snap Inkscape keeps its folder elsewhere, so use the folder that Preferences shows.
3. **Copy all three files** into that folder, directly inside it rather than in a subfolder.
4. **Restart Inkscape.** It reads extensions only when it starts, so close every Inkscape window and open it again.
5. **Check that it loaded.** Open **Extensions → Music Typography**. It has two entries, **Notehead Formatter…** and **General Glyph Formatter…**. The first line of each dialog shows the version you installed, for example `Music Glyph Toolkit 1.3.0`.

### Update

1. Get the three files of the new version, as in step 1 of [Install](#install).
2. Copy all three into the same user extensions folder, replacing the old ones. Replace all of them: a new `.inx` with an old `.py`, or the reverse, will not work.
3. **Updating from 1.0.x:** also **delete `music_glyph_toolkit.inx`** from that folder. That was the old single dialog. If it stays, the old **Music Glyph Toolkit…** entry stays in the menu and fails when you use it.
4. Restart Inkscape.
5. Open **Extensions → Music Typography → Notehead Formatter…** and check that the first line of the dialog shows the new version.

**If the old copy is still running,** the dialog shows an older version, has no version line at all (versions before 1.0.2), or is missing a control that the [CHANGELOG](CHANGELOG.md) names. If the menu still has a **Music Glyph Toolkit…** entry, the 1.0.x dialog is still installed. Check which folder **Edit → Preferences → System → User extensions** shows, replace the files there, delete `music_glyph_toolkit.inx`, and restart Inkscape.

## Pre-Requisites & Safety 

**Text and shapes must be converted to paths!**
Inkscape Python extensions do not have access to your system's typography engine. If you type the number "3" and try to run the tool, it cannot calculate the mathematical curves.
* Always select your objects and press `Ctrl+Shift+C` (Path > Object to Path) before running the toolkit.
* If you have overlapping shapes, press `Ctrl++` (Path > Union) to fuse them into a single path.
*(Note: The extension includes safety checks and will warn you via an alert box if it finds unconverted text or geometry.)*

## Usage Guide

Each formatter is its own entry under **Extensions → Music Typography**, and each has one action: **Apply** formats the canvas. Applying again is safe. A drawing that is already centred and scaled is left in place, and your stems stay where you put them. Both dialogs also have these settings:

* **Coordinate Decimal Places**, **Show semitone guidelines** and **Include LilyPond path data**.
* **Also export to LilyPond (.ly)**: tick it, and the same Apply also writes a `.ly` file from the canvas it has just formatted.
* **LilyPond file (blank: Desktop)**: where the `.ly` goes. Left blank, it is `<document name>.ly` on your Desktop, or in your home folder when there is no Desktop.

### Notehead Formatter
1. Draw your notehead and optional hollow cutout.
2. Convert them to paths (`Ctrl+Shift+C`).
3. Open the Object Properties (`Ctrl+Shift+O`) and set the ID of the main shape to `notehead`. If you have a cutout, set its ID to `hollow`.
4. Open **Extensions → Music Typography → Notehead Formatter…**, enter the desired height in semitones, choose **Stems to place**, and click **Apply**:
   * *Side and middle* (the default) generates `stem-up-side`, `stem-down-side`, `stem-up-middle` and `stem-down-middle`.
   * *Side only* and *Middle only* generate that place's pair. A whole pair of the other place that the file already has is left alone.
   * *One unnamed pair (stem-up, stem-down)* generates `stem-up` and `stem-down` at the side, as the toolkit did before 1.2.0. The Configurator reads the named stems from its 1.5.0 on; choose this for an older Configurator, which reads `stem-up` and `stem-down` only.
5. The tool generates only the stems the file lacks. You can reposition them in Inkscape before exporting. Applying again keeps them where you put them, and moves and scales them with the notehead when it is recentred or given a new height. Delete one to have it regenerated at the computed position. If a stem named for the side sits nearer the centre line than the edge, or one named for the middle sits nearer an edge, Apply says so in a message and formats the canvas all the same.
6. **A file from before 1.2.0** has `stem-up` and `stem-down`. With a named place chosen, Apply stops and asks what they are: set **This file's stem-up and stem-down are** to *Side stems* or *Middle stems*, and Apply gives them that place's names, each rect where it is, then generates the other pair. A file whose stems you dragged to the middle by hand, for example, takes *Middle stems*: it keeps its middle pair and gains a side pair.
7. Optionally, if minims attach their stems elsewhere, choose *One unnamed pair*, then draw a second pair of rectangles after the first Apply and set their IDs to `stem-minim-up` and `stem-minim-down`. The minim pair goes with the unnamed pair only. Draw both or neither: with only one, the tool stops and names the missing one. Later runs keep them where you drew them, move and scale them with the notehead, and include them in the guidelines and full-view bounds. The export adds `-stem-minim-up` / `-stem-minim-down` defines.
8. For stemless noteheads (semibreves, breves, and other whole-note-style notation), uncheck **Stem placemarkers** before applying. No stem rectangles are generated, and the semitone guidelines and full-view bounds are computed from the notehead geometry alone.

### General Glyph Formatter (Clefs, Rests, Accidentals)
1. Draw your glyph and convert it to a path. Union multiple paths if needed.
2. Open **Extensions → Music Typography → General Glyph Formatter…**, enter the desired height in semitones, and click **Apply**.
3. The tool calculates the collective bounding box, centers everything at 0,0, and proportionally scales the drawing to the designated semitone height.

### LilyPond Code Export
1. Format your drawing with either entry: click **Apply**.
2. Optionally reposition stems in Inkscape to fine-tune attachment points.
3. Tick **Also export to LilyPond (.ly)**, optionally choose the output file, and click **Apply** again.
4. Inkscape keeps the formatted canvas and shows a message naming the file it wrote. If anything stops the run, such as a stem placemarker drawn as a path, the message says what to fix, and neither the canvas nor any `.ly` file is changed.

You can also tick the box on the very first Apply: a drawing that has never been formatted is formatted and exported in one go.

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
%% One define for each stem rect in the file, in this order:
%% notehead-basic-notehead-stem-up-side     → '(x . y) where the side up stem attaches
%% notehead-basic-notehead-stem-down-side   → '(x . y) where the side down stem attaches
%% notehead-basic-notehead-stem-up-middle   → '(x . y) where the middle up stem attaches
%% notehead-basic-notehead-stem-down-middle → '(x . y) where the middle down stem attaches
%% With One unnamed pair, as before 1.2.0:
%% notehead-basic-notehead-stem-up / -stem-down → the unnamed pair
%% notehead-basic-notehead-stem-minim-up / -stem-minim-down → the minim pair, when drawn
```

Stem rectangles (the named stems, `stem-up`, `stem-down`, and the minim pair) are automatically excluded from the path export since LilyPond handles stem rendering natively. Only the Notehead Formatter writes stem attachment defines.

**Units:** every exported coordinate, and every `data-lilypond-*` value, is in semitones (1 semitone = 1.0), not staff spaces. A consumer converts semitones to staff spaces by dividing by its staff's semitones per staff space, as the Configurator does from 1.0.1. On a staff with 2 semitones per staff space, for example, use X and Y scales of 0.5 in `make-path-stencil` and halve the stem attachment points.

## From the command line

Both formatters, and a check of the result, also run without Inkscape, from a terminal: for a person with many files, a script, or an AI that writes the SVG. Each command takes the same settings as the dialog, with the same defaults.

### Install

You need Python 3 and the `inkex` library. From the root of this repository, install what the tests use, `inkex` among it:

```bash
python -m pip install -r requirements-dev.txt
```

Or install `inkex` alone, at the version `requirements-dev.txt` pins:

```bash
python -m pip install inkex==1.4.1
```

Run every command below from the root of the repository. Each one runs on a drawing in [`examples/`](examples/README.md).

### The Notehead Formatter

```bash
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=both --output=solid-notehead-formatted.svg examples/solid-notehead.svg
```

The file to format comes last, and `--output` names the file to write. Without `--output`, the result goes to standard output. When the file is already formatted and Apply would change nothing, nothing is written and no `--output` file is made: the file you gave is already the result.

A stemless notehead, such as a semibreve, with **Stem placemarkers** unticked:

```bash
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_placemarkers=false --output=stemless-notehead-formatted.svg examples/stemless-notehead.svg
```

*One unnamed pair (stem-up, stem-down)*, as the toolkit wrote before 1.2.0, and then the same file given named stems, its `stem-up` and `stem-down` taken as middle stems:

```bash
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=unnamed --output=hollow-notehead-unnamed.svg examples/hollow-notehead.svg
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=both --unnamed_pair=middle --output=hollow-notehead-named.svg hollow-notehead-unnamed.svg
```

Also export to LilyPond, to a `.ly` file you name:

```bash
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --export_lilypond=true --lilypond_path=solid-notehead.ly --output=solid-notehead-exported.svg examples/solid-notehead.svg
```

### The General Glyph Formatter

```bash
python music_glyph_toolkit.py --active_tab=tab_glyph --glyph_semitones=8.0 --output=clef-formatted.svg examples/clef.svg
```

### The arguments

`python music_glyph_toolkit.py --help` lists them all. Booleans take `true` or `false`.

| Argument | Dialog control | Values | Default |
|---|---|---|---|
| `--active_tab` | which menu entry | `tab_notehead` (Notehead Formatter) or `tab_glyph` (General Glyph Formatter) | `tab_notehead` |
| `--nh_semitones` | Notehead Height (Semitones) | 0.5 to 20 | `2.0` |
| `--stem_placemarkers` | Stem placemarkers | `true`, or `false` for a stemless notehead | `true` |
| `--stem_places` | Stems to place | `both` (Side and middle), `side`, `middle`, or `unnamed` (One unnamed pair) | `both` |
| `--unnamed_pair` | This file's stem-up and stem-down are | `ask` (Stop and ask), `side` or `middle` | `ask` |
| `--color_stem_up` | Stem-Up Color (Hex) | a hex colour | `#FF00FF` |
| `--color_stem_down` | Stem-Down Color (Hex) | a hex colour | `#00FFFF` |
| `--glyph_semitones` | Target Height (Semitones), General Glyph Formatter | 0.5 to 50 | `4.0` |
| `--round_decimals` | Coordinate Decimal Places | 0 to 6 | `3` |
| `--show_guidelines` | Show semitone guidelines | `true` or `false` | `true` |
| `--include_lilypond_data` | Include LilyPond path data | `true` or `false` | `true` |
| `--export_lilypond` | Also export to LilyPond (.ly) | `true` or `false` | `false` |
| `--lilypond_path` | LilyPond file | the `.ly` file to write; blank is `<document name>.ly` on your Desktop | blank |
| `--output` | — | the SVG file to write; without it, standard output | standard output |

`--id` and `--selected-nodes` are Inkscape's own, and the toolkit ignores them. The notehead's settings do nothing with `--active_tab=tab_glyph`, and `--glyph_semitones` does nothing with `tab_notehead`.

When Apply would stop in Inkscape, the command writes no file, prints the same message to standard error, and exits with a code other than 0. A message that Inkscape shows after a successful Apply, such as the file a `.ly` was saved to, is printed to standard error too.

### Check a file

```bash
python music_glyph_toolkit.py --check examples/clef-formatted.svg
```

The check reads the file and writes nothing. It exits with 0 when the file keeps [format 1](docs/glyph-svg-format.md). Otherwise it exits with 1 and prints one line for each fault, naming the element, the rule and the fix. A drawing that has never been formatted has several, for example:

```
notehead: rule 4: has path data that is not only absolute M, L, C and Z. Apply the formatter again, which rewrites every path that way.
layer1: rule 5: has a transform. Apply the formatter again, which bakes it into the coordinates.
```

## The SVG Format

The files the toolkit writes are in **format 1**, which [`docs/glyph-svg-format.md`](docs/glyph-svg-format.md) sets out as numbered rules, each with what the Configurator's importer does with it. In short:

* **Units:** 1 semitone = 100 SVG units, Y down, the glyph centred on (0, 0). The root's `width`, `height` and `viewBox` fit the notehead, or the glyph, exactly, and `<view id="full-view">` holds the stems as well.
* **Shapes:** every shape is a `<path>` of absolute `M`, `L`, `C` and `Z` commands, and nothing carries a transform.
* **The notehead:** a notehead file has one path `notehead`, at most one path `hollow`, and the height in semitones in `data-semitone-height`. A glyph file has that attribute on every path.
* **Stems:** each stem is a `<rect>`, read by its id: `stem-up-side`, `stem-down-side`, `stem-up-middle` and `stem-down-middle`, or the unnamed pair `stem-up` and `stem-down`, with the optional `stem-minim-up` and `stem-minim-down` beside it. An up stem attaches at its rect's bottom-centre and a down stem at its top-centre. Each pair is whole or absent, and named and unnamed stems are never in one file.
* **LilyPond data:** with **Include LilyPond path data**, each path carries its LilyPond Scheme path: `data-lilypond-notehead`, `data-lilypond-hollow` or `data-lilypond-glyph`.

`python music_glyph_toolkit.py --check <file.svg>` says whether a file keeps those rules, and changes nothing.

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

The two dialogs, `music_glyph_toolkit_notehead.inx` and `music_glyph_toolkit_glyph.inx`, run the same `music_glyph_toolkit.py`. Each fixes its formatter with a hidden `active_tab` parameter. Every run does the same thing:

* **Format** — runs that formatter, then rounds every path to strict M/C/L/Z before measuring the viewport and guidelines. The first run therefore measures what a re-run would, and re-running changes nothing.
* **Export** (when **Also export to LilyPond (.ly)** is ticked) — writes the `.ly` from the document just formatted, and reports the file with a message rather than an abort, so Inkscape keeps the formatted canvas.

## Testing

The test suite has three tiers:

**Tier 1 — Unit tests** (`test_music_glyph_toolkit.py`): pure pytest tests covering every SVG command type, edge cases, all three pipeline functions, semitone parsing, and `data-lilypond-*` attribute format verification. No Inkscape required.

```bash
python -m pytest test_music_glyph_toolkit.py -v
```

**Tier 2 — Integration tests** (`test_integration.py`): Uses `inkex.tester` to run the full extension on the fixture SVGs in `tests/` and compare the output with frozen references in `tests/refs/`. Runs on `inkex` from PyPI, with no Inkscape install; skips only when `inkex` is not installed. `tests/README.md` gives the command that regenerates the references.

**Tier 3 — LilyPond export verification** (same file): Runs Apply with the export ticked and checks the `.ly` it writes (`\version` header, path defines, stem attachment points with ÷100 scaling and Y inversion, the named defines in order) and the `data-lilypond-*` attributes Apply writes. It also runs every combination of the dialogs' choices, every **Stems to place** among them, on an unformatted drawing and on a formatted one, and renames the hand-placed middle pairs of two of the operator's noteheads.

```bash
python -m pytest test_integration.py -v -k "LilyPond or OneApply or DialogCombinations"
```

From the repository root, `python -m pytest` runs both files (install `pytest` with `python -m pip install -r requirements-dev.txt`).

See `tests/README.md` for full setup instructions.

## Contributing

[`CONTRIBUTING.md`](CONTRIBUTING.md) says how to set up, run the suites and add a test, how the maintainer would have the work done, and how a pull request is taken. Ask a question in [Discussions](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/discussions), and report a fault in [Issues](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/issues).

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
