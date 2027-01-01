# Using the toolkit with an AI

An AI cannot draw in Inkscape, but it can write an SVG file as text, and
the toolkit formats and checks that file from a terminal, with no Inkscape
open. This page says what to give the AI, the loop it works in, what it
cannot do, three prompts that work, and where the file goes next. It is
written for the person who asks and for the AI that reads it.

## Contents

- [What to give the AI](#what-to-give-the-ai)
- [The loop](#the-loop)
- [What the AI cannot do](#what-the-ai-cannot-do)
- [Three prompts that work](#three-prompts-that-work)
- [Where the file goes next](#where-the-file-goes-next)

## What to give the AI

Give it these three pages, by their addresses, or the files themselves if
it cannot open a web page:

| Page | Address | What it is for |
|---|---|---|
| The glyph SVG format | <https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/blob/main/docs/glyph-svg-format.md> | the rules a file keeps, numbered, as the check names them |
| The examples | <https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/blob/main/examples/README.md> | drawings and the files the toolkit made of them, and the commands that made them |
| This page | <https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/blob/main/docs/using-with-ai.md> | the loop and the prompts |

To run the commands, the AI needs a terminal with Python 3, a clone of this
repository, and `inkex`, which `requirements-dev.txt` installs:

```bash
python -m pip install -r requirements-dev.txt
```

Every command on this page runs from the root of the repository. An AI with
no terminal can still write the drawing; the person then runs the commands,
or opens the file in Inkscape and clicks **Apply**, and gives the AI what
the check printed.

## The loop

1. **Write the shapes as paths.** One `<svg>` in the SVG namespace, and
   every shape a `<path>` with a fill: no `<rect>`, `<circle>`,
   `<ellipse>`, `<polygon>` or `<text>`. For a notehead, give the head the
   id `notehead` and an optional cutout, filled white, the id `hollow`.
   Draw it at any size and anywhere: the formatter centres and scales it.
   Leave out the stems, the guidelines and the `data-*` attributes: the
   formatter writes them.
2. **Format it with the command.** The Notehead Formatter for a notehead,
   with its height in semitones:

   ```bash
   python music_glyph_toolkit.py --active_tab=tab_notehead --nh_semitones=2.0 --stem_places=both --output=ai-diamond-notehead-formatted.svg examples/ai-diamond-notehead.svg
   ```

   The General Glyph Formatter for a clef, rest, accidental or time
   signature:

   ```bash
   python music_glyph_toolkit.py --active_tab=tab_glyph --glyph_semitones=6.0 --output=ai-flat-formatted.svg examples/ai-flat.svg
   ```

   When the formatter cannot format the file, it writes nothing, prints
   the reason to standard error and exits with a code other than 0.
   [From the command line](../README.md#from-the-command-line) lists every
   argument.
3. **Check it.**

   ```bash
   python music_glyph_toolkit.py --check examples/ai-diamond-notehead-formatted.svg
   ```

   It changes nothing. It prints nothing and exits with 0 when the file
   keeps [format 1](glyph-svg-format.md).
4. **Read the faults.** Otherwise it exits with 1 and prints one line for
   each fault: the element, the rule's number on the format's page, and the
   fix. The check of an unformatted drawing is a fair way to find what is
   wrong before formatting it. Faults the formatter fixes itself, such as
   a missing `data-semitone-height` or a viewport that is not centred, go
   away when it runs; the others are the AI's to correct.
5. **Correct, and go round again**, until the check prints nothing.

Prompt 2 below went round twice. Its first drawing used `<polygon>`, and
the check said:

```
notehead: rule 3: is a <polygon>, not a path. In Inkscape, select it and use Path > Object to Path (Ctrl+Shift+C).
hollow: rule 3: is a <polygon>, not a path. In Inkscape, select it and use Path > Object to Path (Ctrl+Shift+C).
```

The formatter stopped with the same message. The AI wrote each polygon's
points as a path, `M x y L x y L x y Z`, and the second drawing formatted
and passed.

## What the AI cannot do

**It cannot see the result.** The check says that a file keeps the format,
not that the notehead looks right: a lopsided oval, a cutout too thin to
show on a staff line, or a flat that reads as a b all pass. A person looks:

- at the file, in a browser or in Inkscape, where the **Semitone
  Guidelines** layer shows the height, and the magenta and cyan rectangles
  where the stems attach; or
- at the Configurator's preview, after importing it, where the notehead
  stands on a staff beside the others.

Ask the AI to say what it drew in words (its size, where its points are),
and tell it what you see.

## Three prompts that work

Each was run for this page by the loop above. What it wrote and what the
formatter made of it are in [`examples/`](../examples/README.md).

**1. A notehead with named stems.**

> Using the glyph SVG format and the examples of the Music Glyph Toolkit,
> write an SVG of a diamond notehead, one and a half times as wide as it is
> tall, as one path with the id `notehead`. Format it with the Notehead
> Formatter at 2 semitones with stems at the side and in the middle, and
> check it. Correct it until the check prints nothing.

It wrote [`ai-diamond-notehead.svg`](../examples/ai-diamond-notehead.svg),
and the formatter made
[`ai-diamond-notehead-formatted.svg`](../examples/ai-diamond-notehead-formatted.svg),
with `stem-up-side`, `stem-down-side`, `stem-up-middle` and
`stem-down-middle`.

**2. A hollow notehead.**

> Write an SVG of a triangle notehead, point up, with a triangular cutout
> filled white, the head with the id `notehead` and the cutout with the id
> `hollow`. Format it with the Notehead Formatter at 3 semitones, side and
> middle stems, and check it. Correct it until the check prints nothing.

It wrote
[`ai-hollow-triangle-notehead.svg`](../examples/ai-hollow-triangle-notehead.svg),
on the second attempt, as [the loop](#the-loop) tells, and the formatter
made
[`ai-hollow-triangle-notehead-formatted.svg`](../examples/ai-hollow-triangle-notehead-formatted.svg).

**3. A glyph.**

> Write an SVG of a flat sign, a thin stem and a bowl at its foot, as
> filled paths. Format it with the General Glyph Formatter at 6 semitones,
> and check it. Correct it until the check prints nothing.

It wrote [`ai-flat.svg`](../examples/ai-flat.svg), a stem and a bowl as two
paths, and the formatter made
[`ai-flat-formatted.svg`](../examples/ai-flat-formatted.svg).

```bash
python music_glyph_toolkit.py --check examples/ai-hollow-triangle-notehead-formatted.svg
python music_glyph_toolkit.py --check examples/ai-flat-formatted.svg
```

For a Configurator older than 1.5.0, which reads `stem-up` and
`stem-down` only, add *with One unnamed pair* to the prompt: the AI adds
`--stem_places=unnamed`.

## Where the file goes next

The formatted file is imported into the
[Chromatic Notation Configurator](https://configurator.darndestdabbler.org/):
a notehead in step 5, **Noteheads**, a clef in step 10, **Clef**, each with
**Import from SVG…**. The [tutorial](tutorial.md#2-import-it-into-the-configurator)
shows the steps. An AI that goes on to design the notation itself, or to
write the Configurator's files, reads the Configurator's own guide for an
AI:
<https://github.com/darndestdabbler/chromatic-notation-configurator/blob/main/docs/playbook/ai-assisted-workflow.md>.
