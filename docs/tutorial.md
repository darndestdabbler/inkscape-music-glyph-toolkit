# Tutorial: your first notehead

This tutorial takes you from an empty Inkscape document to a notehead that
the [Chromatic Notation Configurator](https://configurator.darndestdabbler.org/)
imports. Then it makes a hollow notehead, and then a clef. It takes about
fifteen minutes.

You need Inkscape 1.x with the toolkit installed: follow
[Installation](../README.md#installation) in the README, and check that
**Extensions → Music Typography** has **Notehead Formatter…** and **General
Glyph Formatter…**.

The pictures below show each shape before and after **Apply**. They are
made from the files in [`examples/`](../examples/README.md), which are the
shapes this tutorial draws, so you can open them in Inkscape and compare
them with yours.

## Contents

- [1. A solid notehead](#1-a-solid-notehead)
- [2. Import it into the Configurator](#2-import-it-into-the-configurator)
- [3. A hollow notehead](#3-a-hollow-notehead)
- [4. A clef](#4-a-clef)
- [What next](#what-next)

## 1. A solid notehead

1. **Start an empty document.** Open Inkscape and choose **File → New**.
   The page size does not matter: the formatter resizes the page to fit
   the notehead.
2. **Draw the notehead.** Choose the **Ellipse** tool (`E`) and drag an
   ellipse about one and a half times as wide as it is tall. Give it a
   black fill and no stroke in **Object → Fill and Stroke**
   (`Ctrl+Shift+F`). To tilt it, as a printed notehead is, switch to the
   **Select** tool (`S`), click the ellipse a second time to show the
   rotation arrows, and drag a corner arrow a little.
3. **Convert it to a path.** With the ellipse selected, choose **Path →
   Object to Path** (`Ctrl+Shift+C`). The toolkit reads paths only, not
   ellipses, rectangles or text.
4. **Name it `notehead`.** Open **Object → Object Properties**
   (`Ctrl+Shift+O`), type `notehead` in the **ID** field, and press
   **Enter** (or click **Set**). This is how the formatter, and the
   Configurator, know which path is the notehead.
5. **Format it.** Choose **Extensions → Music Typography → Notehead
   Formatter…**. Set **Notehead Height (Semitones)** to `2`, leave **Stem
   placemarkers** ticked and **Stems to place** at *Side and middle*, and
   click **Apply**.

The notehead is now centred on (0, 0) and exactly 2 semitones tall, 200
units in the file. Four stem rectangles are beside it, magenta for the up
stems and cyan for the down stems, at the side and in the middle, and the
**Semitone Guidelines** layer marks each semitone with a pair of dashed
lines. Close the dialog.

| Before Apply | After Apply |
|---|---|
| ![The drawing before Apply: a small tilted black ellipse near the top left of an empty A4 page](images/tutorial/solid-notehead-before.svg) | ![The formatted notehead: the ellipse centred, with a magenta up stem at its right and a cyan down stem at its left, another pair in the middle, and dashed semitone guidelines](images/tutorial/solid-notehead-after.svg) |

You can drag a stem rectangle to where the stem should attach on your
notehead. Applying again keeps it where you put it. Delete one, and the next
Apply puts it back at the computed place.

6. **Save it.** Choose **File → Save As…**, keep the type **Inkscape SVG**,
   and name it, for example, `my-notehead.svg`.
7. **Check it** (optional, and needs Python with `inkex`, as
   [From the command line](../README.md#from-the-command-line) says). The
   check reads the file, changes nothing, and says whether it keeps
   [format 1](glyph-svg-format.md), the format the Configurator reads. Here
   it is on the example this section draws:

   ```bash
   python music_glyph_toolkit.py --check examples/solid-notehead-formatted.svg
   ```

   It prints nothing and exits with 0. Give it your own file's name in place
   of the example's. If it prints lines, each names the element, the rule
   and the fix; fix them in Inkscape and **Apply** again.

## 2. Import it into the Configurator

1. Open the Configurator at
   **<https://configurator.darndestdabbler.org/>**. Nothing is installed.
   It reads the named stems this tutorial made from its 1.5.0.
2. Go to step 5, **Noteheads**, and choose **Your own notehead**.
3. Click a notehead on the staff. In the notehead panel's **Shape** row,
   click **Import from SVG…** and choose `my-notehead.svg` (or drop the
   file on it).
4. The panel shows your notehead enlarged. Click it at the height that
   should sit on the pitch, or press **Done** to keep its middle.

The staff now draws your notehead, with its stems where your rectangles
are. If the file is refused, the message says what is wrong; run the check
of step 7 on it, which names the rule. The Configurator's
[README](https://github.com/darndestdabbler/chromatic-notation-configurator#2-import-the-shape-into-the-configurator)
says what its importer reads.

## 3. A hollow notehead

A hollow notehead, such as a minim's, is the notehead with a cutout drawn
on top of it.

1. In a new document, draw the notehead as in steps 1–4 of section 1: an
   ellipse, converted to a path, with the ID `notehead`.
2. Draw a smaller ellipse inside it, with a **white** fill and no stroke,
   and tilt it the other way if you like.
3. Convert it to a path (`Ctrl+Shift+C`) and give it the ID `hollow` in
   **Object Properties**.
4. **Extensions → Music Typography → Notehead Formatter…**, height `2`,
   **Apply**, and save it as, for example, `my-hollow-notehead.svg`.

The formatter moves and scales the cutout with the notehead, and the stems
attach to the outline of the notehead as before.

| Before Apply | After Apply |
|---|---|
| ![The drawing before Apply: a tilted black ellipse with a smaller white ellipse inside it, near the top left of an empty A4 page](images/tutorial/hollow-notehead-before.svg) | ![The formatted hollow notehead: the black ellipse with its white cutout, centred, with side and middle stems and dashed semitone guidelines](images/tutorial/hollow-notehead-after.svg) |

```bash
python music_glyph_toolkit.py --check examples/hollow-notehead-formatted.svg
```

Import it into the Configurator as in section 2. The Configurator reads the
cutout as the notehead's hollow.

## 4. A clef

A clef, a rest, an accidental or a time signature is formatted by the
**General Glyph Formatter**. It has no stems, and no path needs an ID: every
path in the drawing is the glyph.

1. Start a new document and draw the clef. This tutorial's C clef is two
   bars, drawn with the **Rectangle** tool (`R`), and two curls, drawn with
   the **Pen** tool (`B`). Give every part a black fill and no stroke.
2. Select everything (`Ctrl+A`) and convert it to paths (`Ctrl+Shift+C`).
   Overlapping parts may stay separate paths, or be joined with **Path →
   Union** (`Ctrl++`). Text, such as a `4` for a time signature, must be
   converted too.
3. Choose **Extensions → Music Typography → General Glyph Formatter…**,
   set **Target Height (Semitones)** to `8`, and click **Apply**.

The drawing is centred on (0, 0) and scaled, all its paths together, to 8
semitones, 800 units.

| Before Apply | After Apply |
|---|---|
| ![The drawing before Apply: a small C clef of two bars and two curls near the top left of an empty A4 page](images/tutorial/clef-before.svg) | ![The formatted C clef: the two bars and two curls centred and scaled to eight semitones, with dashed semitone guidelines](images/tutorial/clef-after.svg) |

Save it, and check it as before:

```bash
python music_glyph_toolkit.py --check examples/clef-formatted.svg
```

In the Configurator, go to step 10, **Clef**, and use **Import from SVG…**
beside the **Clef** dropdown. Then choose its **Anchor**, the point of the
clef that sits on its pitch.

## What next

- The [README](../README.md#usage-guide) says what every control of the two
  dialogs does, and how to export a `.ly` file for LilyPond.
- [The glyph SVG format](glyph-svg-format.md) sets out, rule by rule, what
  the formatter writes and what the Configurator reads.
- [Using the toolkit with an AI](using-with-ai.md) shows how an AI writes
  these files with no Inkscape open, with the commands of
  [From the command line](../README.md#from-the-command-line).
