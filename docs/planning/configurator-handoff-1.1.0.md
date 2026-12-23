# Handoff to the Configurator: Music Glyph Toolkit 1.1.0

**For:** the Configurator tutorial (Configurator session 68). It should name
the toolkit's dialogs as they are from 1.1.0.
**From:** toolkit session 15, 2026-12-22. 1.1.0 is released by toolkit
session 16.

## What changed for someone following the tutorial

| Before (1.0.x) | From 1.1.0 |
|---|---|
| One entry: **Extensions › Music Typography › Music Glyph Toolkit…**, with tabs | Two entries: **Extensions › Music Typography › Notehead Formatter…** and **… › General Glyph Formatter…** |
| Two files to install: `music_glyph_toolkit.inx`, `music_glyph_toolkit.py` | Three files: `music_glyph_toolkit_notehead.inx`, `music_glyph_toolkit_glyph.inx`, `music_glyph_toolkit.py`. Updating from 1.0.x also means deleting the old `music_glyph_toolkit.inx` |
| **Action:** *Update SVG Canvas* or *Export to LilyPond (.ly)* | No Action menu. **Apply** always formats the canvas |
| Exporting an unformatted file failed with *"contains forbidden commands … Run the Notehead or Glyph formatter first"* | Tick **Also export to LilyPond (.ly)**, and the same Apply formats, then exports. That message no longer exists |
| The `.ly` always went to the Desktop, and the canvas was "left unchanged" | **LilyPond file (blank: Desktop)** chooses the file. Inkscape keeps the formatted canvas and shows *"LilyPond file saved to: …"* |
| Release zip: none on the Releases page | `inkscape-music-glyph-toolkit-1.1.0.zip` on the Releases page, once session 16 has run |

## The Notehead Formatter dialog, top to bottom

1. `Music Glyph Toolkit 1.1.0` (the version line)
2. **Notehead Height (Semitones):** (default `2.0`)
3. **Stem placemarkers** (ticked; untick it for semibreves and breves)
4. **Stem-Up Color (Hex):** and **Stem-Down Color (Hex):**
5. **Coordinate Decimal Places:**, **Show semitone guidelines**, **Include LilyPond path data**
6. **Also export to LilyPond (.ly)** (unticked)
7. **LilyPond file (blank: Desktop):**

The **General Glyph Formatter** dialog has **Target Height (Semitones):**
(default `4.0`) in place of items 2 to 4, and the same items 5 to 7.

## The tutorial's diamond, step by step

1. Draw the diamond and its hollow, and give them the ids `notehead` and
   `hollow`.
2. Open **Extensions › Music Typography › Notehead Formatter…** and click
   **Apply**. The diamond is centred and scaled, and stems are generated.
3. Move the stems if you need to. Applying again keeps them where you put
   them.
4. Tick **Also export to LilyPond (.ly)** and click **Apply** again.

The SVG the Configurator imports is unchanged: the same ids, the same
`data-semitone-height` and `data-lilypond-*` attributes, the same stem
`<rect>` placemarkers and the same viewport. The only change in the file is
that a second Apply no longer moves the width, `viewBox` or guidelines by
0.001.
