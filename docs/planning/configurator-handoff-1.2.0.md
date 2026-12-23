# Handoff to the Configurator: Music Glyph Toolkit 1.2.0

**For:** the Configurator's importer and its README (Configurator session
104), which read the named stems. They should name the toolkit's dialog as
it is from 1.2.0.
**From:** toolkit session 17, 2026-12-23. 1.2.0 is released by toolkit
session 18. The design is in `docs/planning/session-17-stem-places.md`.

## The ids

| Rect id | Place | Attachment point | `.ly` define |
|---|---|---|---|
| `stem-up-side` | side | bottom-centre | `<file>-notehead-stem-up-side` |
| `stem-down-side` | side | top-centre | `<file>-notehead-stem-down-side` |
| `stem-up-middle` | middle | bottom-centre | `<file>-notehead-stem-up-middle` |
| `stem-down-middle` | middle | top-centre | `<file>-notehead-stem-down-middle` |
| `stem-up` | none (unnamed) | bottom-centre | `<file>-notehead-stem-up` |
| `stem-down` | none (unnamed) | top-centre | `<file>-notehead-stem-down` |
| `stem-minim-up` | unnamed pair only | bottom-centre | `<file>-notehead-stem-minim-up` |
| `stem-minim-down` | unnamed pair only | top-centre | `<file>-notehead-stem-minim-down` |

Every stem is a `<rect>`, read by id, with no transform. Points are in SVG
units (1 semitone = 100, Y down); the `.ly` writes them ÷100 with Y
inverted. The `.ly` writes one define for each stem rect in the file, in
the order of the table: side up, side down, middle up, middle down, then
`-stem-up`, `-stem-down` and the minim pair.

Side stems go where `stem-up` and `stem-down` always went: the up stem at
the outline's rightmost point, the down stem at its leftmost. Middle stems
are centred on x = 0. Their ends meet the outline across the stem's width,
so both corners touch the notehead.

## What a file holds, by the dialog's choice

| **Stems to place** | The file's stems |
|---|---|
| *Side and middle* (the default) | `stem-up-side`, `stem-down-side`, `stem-up-middle`, `stem-down-middle` |
| *Side only* | `stem-up-side`, `stem-down-side`, plus a whole middle pair the file already had |
| *Middle only* | `stem-up-middle`, `stem-down-middle`, plus a whole side pair the file already had |
| *One unnamed pair (stem-up, stem-down)* | `stem-up`, `stem-down`, and the minim pair when drawn: the toolkit before 1.2.0, byte for byte |
| **Stem placemarkers** unticked | no stem (a minim pair drawn by hand is kept) |

The toolkit never writes a file that the importer's rules refuse. A file
has named stems or the unnamed pair, never both. Each named pair is whole
or absent, and the minim pair appears only with the unnamed pair. Apply
stops, changing nothing, rather than leave one of those:

| When | The message says |
|---|---|
| A named pair has one rect, and that place is not among those to place | `Missing stem placemarker: <id>.`, and to draw it, delete its partner, or choose a **Stems to place** that includes that place |
| `stem-up` or `stem-down` is in the file, a named place is chosen, and **This file's stem-up and stem-down are** is *Stop and ask* | to set that control to *Side stems* or *Middle stems*, or to choose *One unnamed pair (stem-up, stem-down)* |
| Named stems are in the file and *One unnamed pair* is chosen | which named rects there are, and to choose a named place or delete them |
| The minim pair is in a file whose stems are, or are about to be, named | that the minim pair goes with the unnamed pair only: delete it, or choose *One unnamed pair* |
| `stem-up` would be renamed to a name the file already has | to delete one of them, or name the pair for the other place |

## The Notehead Formatter dialog, top to bottom

1. `Music Glyph Toolkit 1.2.0` (the version line)
2. **Notehead Height (Semitones):** (default `2.0`)
3. **Stem placemarkers** (ticked; untick it for semibreves and breves)
4. **Stems to place:** *Side and middle* (default), *Side only*, *Middle
   only*, *One unnamed pair (stem-up, stem-down)*
5. **This file's stem-up and stem-down are:** *Stop and ask* (default),
   *Side stems*, *Middle stems*
6. **Stem-Up Color (Hex):** and **Stem-Down Color (Hex):**, which colour
   the up and down stems of both places
7. **Coordinate Decimal Places:**, **Show semitone guidelines**,
   **Include LilyPond path data**
8. **Also export to LilyPond (.ly)** (unticked)
9. **LilyPond file (blank: Desktop):**

The **General Glyph Formatter** is unchanged except for its version line,
and removes every stem, named or not.

## For the README and tutorial

- **Until the Configurator 1.5.0 is released**, tell readers to choose *One
  unnamed pair (stem-up, stem-down)*. That writes the file every
  Configurator reads.
- **A file from before 1.2.0** gains its four stems in one Apply. Set
  **This file's stem-up and stem-down are** to the place its pair is in,
  leave **Stems to place** at *Side and middle*, and Apply. The pair takes
  that place's names, unmoved, and the other pair is generated.
- **A stem whose position disagrees with its name** draws a message such
  as *"stem-up-side is named for the side, but its centre (x = 0.02) is
  nearer the notehead's centre line than its edge: it reads as a middle
  stem. Nothing was renamed or moved."* The file is saved all the same.
  The importer reads the place from the names, never from the position.
