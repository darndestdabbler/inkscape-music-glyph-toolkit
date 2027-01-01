# Examples

Each example is a drawing as Inkscape saves it, never formatted, beside the
file the toolkit makes from it. Each formatted file keeps
[format 1](../docs/glyph-svg-format.md), and `--check` finds no fault in it.

| Example | The drawing | The formatted file | What it shows |
|---|---|---|---|
| Solid notehead | [`solid-notehead.svg`](solid-notehead.svg) | [`solid-notehead-formatted.svg`](solid-notehead-formatted.svg) | a tilted ellipse, drawn with arcs and a rotation, with the four named stems |
| Hollow notehead | [`hollow-notehead.svg`](hollow-notehead.svg) | [`hollow-notehead-formatted.svg`](hollow-notehead-formatted.svg) | the same ellipse with a `hollow` cutout, with the four named stems |
| Stemless notehead | [`stemless-notehead.svg`](stemless-notehead.svg) | [`stemless-notehead-formatted.svg`](stemless-notehead-formatted.svg) | a semibreve, formatted with **Stem placemarkers** unticked, so it has no stems |
| Clef | [`clef.svg`](clef.svg) | [`clef-formatted.svg`](clef-formatted.svg) | a C clef of four paths, formatted by the General Glyph Formatter |

## The commands that made them

Run them from the root of the repository, after `python -m pip install -r
requirements-dev.txt`. Each reads the drawing and writes the formatted file
with `--output`. Every other setting is the dialog's default: 3 decimal
places, guidelines shown, and LilyPond path data included.

```bash
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=both --output=examples/solid-notehead-formatted.svg examples/solid-notehead.svg
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=both --output=examples/hollow-notehead-formatted.svg examples/hollow-notehead.svg
python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_placemarkers=false --output=examples/stemless-notehead-formatted.svg examples/stemless-notehead.svg
python music_glyph_toolkit.py --active_tab=tab_glyph --glyph_semitones=8.0 --output=examples/clef-formatted.svg examples/clef.svg
```

Check a formatted file:

```bash
python music_glyph_toolkit.py --check examples/solid-notehead-formatted.svg
```

`test_integration.py` runs each command again and compares what it writes,
byte for byte, with the formatted file here, then runs the check on it.
