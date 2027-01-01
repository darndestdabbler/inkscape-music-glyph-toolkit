# The glyph SVG format

**Format 1.** This is the format of the SVG files that the Music Glyph Toolkit
1.2.0 writes: a **notehead file** from the Notehead Formatter and a **glyph
file** (a clef, rest, accidental or time signature) from the General Glyph
Formatter. Its main reader is the
[Chromatic Notation Configurator](https://github.com/darndestdabbler/chromatic-notation-configurator)'s
SVG importer. This page describes format 1 as the toolkit writes it, and the
format stays the same until this page gives a new version.

The format is XML. There is no JSON Schema for it, because it is not JSON,
and no XML schema either. The toolkit checks a file itself, without changing
it:

```bash
python music_glyph_toolkit.py --check examples/solid-notehead-formatted.svg
```

The check writes nothing. It exits with 0 when the file keeps every rule
below. Otherwise it exits with 1 and prints one line for each fault. The
line names the element by its id (or by its tag, when it has no id), the
rule by its number on this page, and the fix:

```
notehead: rule 7: has no data-semitone-height: it needs the height in semitones, a number from 0.5 to 20. Apply the Notehead Formatter, which writes the height you give it.
```

A file that the formatter has just written always passes. Called with
anything but one file, the check exits with 2.

Each rule says what the toolkit does about it, and what the Configurator's
importer does with it and what it refuses. *Refuses* means that the import
stops with a message and imports nothing. *Warns* means that the import goes
on and shows a warning.

## Contents

- [The file](#the-file): rules 1–2
- [Shapes](#shapes): rules 3–5
- [The notehead and its height](#the-notehead-and-its-height): rules 6–7
- [Stems](#stems): rules 8–11
- [Viewport](#viewport): rules 12–13
- [LilyPond path data](#lilypond-path-data): rules 14–15
- [What a reader ignores](#what-a-reader-ignores)
- [The rules at a glance](#the-rules-at-a-glance)

## The file

### Rule 1: an SVG document in semitone units

The file is an XML document whose root is `<svg>` in the SVG namespace,
`http://www.w3.org/2000/svg`. Coordinates are SVG user units: **1 semitone =
100 units**, with Y pointing down, and the glyph centred on (0, 0).

- **Toolkit:** every Apply scales the drawing so that its height is the
  chosen number of semitones × 100, and centres it.
- **Importer:** refuses a file that has no `<svg>` element, or no `<svg>`
  root.

### Rule 2: a notehead file or a glyph file

A file is a **notehead file** when it has a path with the id `notehead`,
no path with another id carries `data-semitone-height` (rule 7), and no path carries
`data-lilypond-glyph` (rule 14). Any other file is a **glyph file**. The
rules that follow say which kind of file each applies to.

- **Toolkit:** the Notehead Formatter writes a notehead file. The General
  Glyph Formatter writes a glyph file, and it sets `data-semitone-height` on
  every path, even a path whose id is `notehead`.
- **Importer:** the person who imports the file picks the kind. A *shape*
  import reads a notehead file, and a *clef* import reads a glyph file (see
  rules 6 and 14).

## Shapes

### Rule 3: every shape is a path

Outside `<defs>` and the guidelines layer (see
[What a reader ignores](#what-a-reader-ignores)), nothing is drawn except
`<path>` elements and the stem rects of rule 8. There is no `<text>`, no
other `<rect>`, and no `<circle>`, `<ellipse>`, `<line>`, `<polygon>`,
`<polyline>`, `<use>`, `<image>`, `<foreignObject>` or nested `<svg>`.

- **Fix:** in Inkscape, select the shape and use **Path → Object to Path**
  (`Ctrl+Shift+C`). Unlink a clone with **Edit → Clone → Unlink Clone**.
- **Toolkit:** Apply cannot measure text or a shape. The General Glyph
  Formatter stops when it finds text or a basic shape. The Notehead
  Formatter stops when `notehead` or `hollow` is not a path. Neither
  formatter moves or scales a shape that is not a path.
- **Importer:** refuses `<text>`, `<use>`, `<image>` and a nested `<svg>`. A
  clef import reads a rect, circle, ellipse, polygon or polyline as the path
  it draws. A shape import reads only `#notehead` and `#hollow`.

### Rule 4: strict M, L, C and Z

Every path's `d` uses only the absolute commands `M` (move), `L` (line), `C`
(cubic Bézier) and `Z` (close path), each with its full list of numbers.
There is no `H`, `V`, `S`, `Q`, `T` or `A`, and no relative (lower-case)
command. The numbers are rounded to the dialog's **Coordinate Decimal
Places**.

- **Toolkit:** every Apply rewrites every path this way, and turns arcs and
  quadratic curves into cubic Béziers.
- **Importer:** stores such a path exactly as it is. Any other path it
  converts to `M`, `L`, `C` and `Z` itself.

### Rule 5: no transform

No path, stem rect, group or layer has a `transform` attribute. A reader
reads `d`, `x`, `y`, `width` and `height` as they are.

- **Toolkit:** every Apply bakes each transform into the coordinates: a
  rotated or flipped group, a translated layer, a flipped rect. A stem rect
  with a transform becomes its axis-aligned bounding box.
- **Importer:** applies a transform (`matrix`, `translate`, `scale`,
  `rotate`, `skewX`, `skewY`) on an element and its ancestors, and refuses a
  transform it cannot read. The pre-baked path of rule 15 does not carry
  the transform, so on a path drawn through a transform the importer warns,
  ignores the `data-lilypond-*` attribute, and converts the `d`.

## The notehead and its height

### Rule 6: one `notehead`, at most one `hollow`

*Notehead file.* Exactly one element has the id `notehead`, and it is a
path. At most one element has the id `hollow`, and it is a path: the cutout
drawn over the notehead, as in a minim. No second element anywhere in the
file has either id: not in `<defs>`, and not in the guidelines layer. No other path's id contains
`notehead` or `hollow`. The file may have other paths: the formatter moves
and scales them with the notehead, and the export writes each one.

- **Toolkit:** the Notehead Formatter needs exactly one path whose id
  contains `notehead`. It gives that path the id `notehead`, and the first
  path whose id contains `hollow` the id `hollow`.
- **Importer:** a shape import refuses a file with no `id="notehead"`, and
  reads `#hollow` as the cutout. It ignores every other path. A clef import
  reads `#notehead` when the file has no `data-lilypond-glyph` path (rule
  14).

### Rule 7: `data-semitone-height`

The height of the glyph in semitones is a number in the attribute
`data-semitone-height`.

- *Notehead file:* on `#notehead` only, from 0.5 to 20.
- *Glyph file:* on every path, the same value on each, from 0.5 to 50.

That height × 100 is the height of the viewport (rule 12).

- **Toolkit:** writes the dialog's **Notehead Height (Semitones)** or
  **Target Height (Semitones)** there on every Apply.
- **Importer:** reads it as the height of the shape or clef. When it is
  missing, the importer takes the viewBox's height ÷ 100 and warns. When
  there is no viewBox either, it refuses the file.

## Stems

*Notehead file.* The stems are rectangles that mark where a stem meets the
notehead, read by their id. The toolkit writes no `data-stem-*` attributes
for them. A **glyph file has no stem**: the General Glyph Formatter removes
every one.

### Rule 8: a stem is a `<rect>` with a known id

Each stem is a `<rect>` with one of the ids in this table, and with
numeric `x`, `y`, `width` and `height`, the width and height greater than 0.
No other element has an id that begins with `stem-`.

| Rect id | Pair | Drawn by | Attachment point |
|---|---|---|---|
| `stem-up-side` | side | the tool, with *Side and middle* or *Side only* | bottom-centre |
| `stem-down-side` | side | the tool, with *Side and middle* or *Side only* | top-centre |
| `stem-up-middle` | middle | the tool, with *Side and middle* or *Middle only* | bottom-centre |
| `stem-down-middle` | middle | the tool, with *Side and middle* or *Middle only* | top-centre |
| `stem-up` | unnamed | the tool, with *One unnamed pair* (the toolkit before 1.2.0) | bottom-centre |
| `stem-down` | unnamed | the tool, with *One unnamed pair* (the toolkit before 1.2.0) | top-centre |
| `stem-minim-up` | minim | you, optionally | bottom-centre |
| `stem-minim-down` | minim | you, optionally | top-centre |

The attachment point is where the stem meets the notehead: the
bottom-centre of an up rect, `(x + width/2, y + height)`, and the top-centre
of a down rect, `(x + width/2, y)`. It is in SVG units (1 semitone = 100,
Y down). The `.ly` export writes one define for each stem rect, named
`<file>-notehead-<rect id>`, in the order of the table. Each point is ÷ 100,
with Y negated.

Side stems go where `stem-up` and `stem-down` always went: the up stem at
the outline's rightmost point, and the down stem at its leftmost point.
Middle stems are centred on x = 0. Their ends meet the outline across the
stem's width, so both corners touch the notehead. The place of a stem is
its name, never its position. A stem that the person has dragged keeps its
name.

- **Toolkit:** Apply stops, naming the stem, when a placemarker is not a
  `<rect>`.
- **Importer:** reads each stem by its id. It ignores an unnamed or minim
  stem that is not a `<rect>`, and warns. It refuses a named stem that is
  not a `<rect>`, as a pair with a rect missing (rule 9). It ignores an id
  that is not in the table. A clef import skips every element whose id
  begins with `stem-`, so a path with such an id is left out of the clef.

### Rule 9: each pair whole or absent

The side pair, the middle pair and the unnamed pair each have both of their
rects or neither.

- **Toolkit:** Apply generates any stem the file lacks, of the places that
  **Stems to place** chooses. It stops, changing nothing, when a named pair
  has one rect and that place is not to be placed.
- **Importer:** refuses a named pair with one rect missing. With one rect
  of the unnamed pair, it warns and puts the missing anchor at (0, 0).

### Rule 10: named or unnamed, never both

A file has named stems (`stem-…-side`, `stem-…-middle`) or the unnamed pair
(`stem-up`, `stem-down`), never both.

- **Toolkit:** Apply stops when the file has named stems and *One unnamed
  pair* is chosen. When the file has the unnamed pair and a named place is
  chosen, it stops, unless **This file's stem-up and stem-down are** says
  which place the pair is. The pair then takes that place's names.
- **Importer:** refuses a file with both.

### Rule 11: the minim pair

The minim pair, `stem-minim-up` and `stem-minim-down`, is for a minim that
attaches its stems somewhere else. It has both rects or neither, and it is
never in a file with named stems. It goes with the unnamed pair.

- **Toolkit:** Apply stops when only one of the pair is drawn, and when the
  file has the pair and its stems are named or about to be named. A pair
  drawn by hand is kept, moved and scaled with the notehead, even with
  **Stem placemarkers** unticked.
- **Importer:** refuses the minim pair beside named stems. With only one
  minim rect, it warns and the minim anchors copy the others. Without
  `stem-up` and `stem-down`, it warns and ignores the minim pair.

### What a file holds, by the dialog's choice

| **Stems to place** | The file's stems |
|---|---|
| *Side and middle* (the default) | `stem-up-side`, `stem-down-side`, `stem-up-middle`, `stem-down-middle` |
| *Side only* | `stem-up-side`, `stem-down-side`, and a whole middle pair that the file already had |
| *Middle only* | `stem-up-middle`, `stem-down-middle`, and a whole side pair that the file already had |
| *One unnamed pair (stem-up, stem-down)* | `stem-up`, `stem-down`, and the minim pair when drawn |
| **Stem placemarkers** unticked | no stem, except a minim pair drawn by hand |

The importer reads the named stems from the Configurator 1.5.0 on. A shape
with both named pairs gets two sets of anchors.

## Viewport

### Rule 12: the viewport is the glyph's box

The root `<svg>` has `width`, `height` and `viewBox`, fitted exactly to the
notehead (or, in a glyph file, to all the paths together), with no margin:

```
height  = h = data-semitone-height × 100
width   = w = h × (the glyph's width ÷ its height)
viewBox = "-w/2 -h/2 w h"
```

`width` and `height` are plain numbers, with no unit. The bounding box of
the notehead (or of all the paths) is centred on (0, 0), and it is `w` wide
and `h` high. Each of these holds to within 2 SVG units (0.02 semitone).
The formatter leaves a drawing where it is when it is within 1 unit of its
place and height, and rounding to whole units (**Coordinate Decimal Places**
0) can add as much again.

- **Toolkit:** sets all three on every Apply, from the paths as rounded.
- **Importer:** takes the shape's natural width and height from the
  viewBox. With no viewBox, it reads the root's `width` and `height`, and
  warns. With no width at all, it refuses the file.

### Rule 13: the full view

A `<view id="full-view">`, a child of the root, has a `viewBox` that is the
smallest box holding the viewport and every stem rect, to within 2 SVG
units. In a file with no stems, it is the viewport. A program shows the glyph with its stems by
pointing at it:

```html
<img src="notehead.svg#full-view" />
```

- **Toolkit:** rewrites it on every Apply.
- **Importer:** does not read it.

## LilyPond path data

The **Include LilyPond path data** option (on by default) writes each
path's LilyPond Scheme path into a `data-lilypond-*` attribute on the path,
so a reader needs no path conversion of its own.

| Attribute | Element | Kind of file |
|---|---|---|
| `data-lilypond-notehead` | `#notehead` | notehead file |
| `data-lilypond-hollow` | `#hollow`, when there is one | notehead file |
| `data-lilypond-glyph` | each path | glyph file |

### Rule 14: all or none, each on its own path

Either every element in the table for the file's kind carries its
attribute, or none does. No element carries an attribute that the table
does not give it: no `data-lilypond-glyph` in a notehead file, no
`data-lilypond-notehead` or `data-lilypond-hollow` in a glyph file, and none
on another path of a notehead file.

- **Toolkit:** every Apply removes every `data-lilypond-*` attribute, then
  writes them again when the option is ticked. Unticked, the file has none.
  Edit a path by hand after an Apply and its attribute is stale until the
  next Apply (rule 15).
- **Importer:** with no attribute, it warns, and its LilyPond export
  converts the `d` instead. A shape import warns about `data-lilypond-glyph`
  on `#notehead` or `#hollow` and ignores it. A clef import reads every path
  that has `data-lilypond-glyph` as the clef, and warns about a notehead
  attribute on the same path. It uses the pre-baked paths only when every
  glyph path has one. When one is missing, it warns and converts the `d` of
  the whole glyph.

### Rule 15: each value is its path

The value is the path's own commands, in order, as a quoted Scheme list.
Each coordinate is the path's coordinate ÷ 100, with Y negated (SVG's Y
points down, and LilyPond's points up), rounded to 4 decimal places:

```scheme
'(
    (moveto 0.8 0.0)
    (curveto 0.8 -0.56 0.44 -1.0 0.0 -1.0)
    (curveto -0.44 -1.0 -0.8 -0.56 -0.8 0.0)
    (curveto -0.8 0.56 -0.44 1.0 0.0 1.0)
    (curveto 0.44 1.0 0.8 0.56 0.8 0.0)
    (closepath))
```

`M`, `L`, `C` and `Z` become `moveto`, `lineto`, `curveto` and `closepath`.
The toolkit writes one command on each line, indented four spaces. The
check compares the commands and their numbers, not the spacing.

- **Toolkit:** writes the value from the path as it has just rounded it.
- **Importer:** parses the value and stores it, written again from its
  numbers. It refuses a value that does not parse, because it accepts only
  `moveto`, `lineto`, `curveto` and `closepath` with numbers. It does not
  compare the value with the `d`, so a stale value is imported as it is.
  Run the check before the import to catch one.

A reader can put the value straight into a LilyPond define:

```javascript
const noteheadElem = svgDoc.querySelector('#notehead');
const lilypondPath = noteheadElem.getAttribute('data-lilypond-notehead');
// lilypondPath is ready to embed: #(define my-path <value>)
```

## What a reader ignores

These are in every file the toolkit writes, and no rule governs them, except
that neither the guidelines layer nor `<defs>` holds a second element with
the id `notehead` or `hollow` (rule 6):

- **The guidelines layer**, `<g id="guidelines-layer">`, labelled
  *Semitone Guidelines*. It holds one group of two dashed `<line>` elements
  for each semitone, and is shown or hidden by **Show semitone
  guidelines**. It is there to help you draw. The [README](../README.md#guidelines)
  describes it.
- Inkscape's own elements and attributes: `sodipodi:namedview`, `<defs>`,
  and `inkscape:*` and `sodipodi:*` attributes.
- Colours and styles. The toolkit colours the stems with the dialog's
  **Stem-Up Color** and **Stem-Down Color**. A reader takes no meaning from
  colour.

## The rules at a glance

| Rule | Applies to | The importer |
|---|---|---|
| 1. An SVG document in semitone units | both | refuses a file with no `<svg>` |
| 2. A notehead file or a glyph file | both | the person picks a shape or a clef import |
| 3. Every shape is a path | both | refuses text, clones, images and nested SVG |
| 4. Strict M, L, C and Z | both | converts any other path itself |
| 5. No transform | both | applies it, and ignores the pre-baked path |
| 6. One `notehead`, at most one `hollow` | notehead | refuses a shape import with no `#notehead` |
| 7. `data-semitone-height` | both | derives it from the viewBox, and warns |
| 8. A stem is a `<rect>` with a known id | notehead | refuses a named stem that is not a rect; ignores another, and warns |
| 9. Each pair whole or absent | notehead | refuses a half named pair, and warns about a half unnamed pair |
| 10. Named or unnamed, never both | notehead | refuses both |
| 11. The minim pair | notehead | refuses it beside named stems |
| 12. The viewport is the glyph's box | both | reads the viewBox, and refuses a file with no width |
| 13. The full view | both | does not read it |
| 14. LilyPond data: all or none, each on its own path | both | converts the `d` when it is missing, and warns |
| 15. Each value is its path | both | refuses a value that does not parse |
