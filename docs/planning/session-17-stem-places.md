# Session 17: side stems and middle stems, named

A short design note, written before any code changes, for the operator to
approve. It settles what the session plan proposes and leaves open. The
plan's background is in `docs/sessions/session-plan.md`, Session 17: a
stem's place, at the side of the notehead or in its middle, is a choice
within a notation, so one notehead file carries both places. The toolkit
names the stems it places `stem-up-side`, `stem-down-side`,
`stem-up-middle` and `stem-down-middle`.

All values below are in semitones, as the `.ly` export writes them: SVG
units ÷100, with Y inverted, so an up stem's attachment is positive.

## 1. Middle stem placement

The four heads, from `D:\notehead-configs`, as the operator drew them. Each
drawing shows the side stems where the toolkit puts `stem-up` and
`stem-down` today (filled), the middle stems the operator placed by hand
(black outline), and two candidate heights for the middle stems' attachment:

- **A** (dashed red): the rule the plan proposed. The stem is centred on
  x = 0. The up stem's bottom sits on the highest point where the vertical
  x = 0 crosses the outline, and the down stem's top on the lowest.
- **B** (solid green): the same, taken across the stem's width rather than
  on its centre line. The up stem's bottom sits on the lowest point of the
  outline's top edge between x = −w/2 and x = +w/2, and the down stem's top
  on the highest point of its bottom edge there. w is the stem width the
  toolkit already uses: the notehead's height ÷9, and at least 20 units.
  Both of the stem's corners then touch the notehead, and no gap shows
  beside a point or a slope.

| Oval-30-SplitHollow | KiteUp |
|---|---|
| ![Oval](session-17-stem-places/oval.svg) | ![Kite](session-17-stem-places/kite.svg) |

| Heart-Left | Parallelogram-SplitHollow |
|---|---|
| ![Heart](session-17-stem-places/heart.svg) | ![Parallelogram](session-17-stem-places/parallelogram.svg) |

| Head | Height | Up: by hand | Up: A | Up: B | Down: by hand | Down: A | Down: B |
|---|---|---|---|---|---|---|---|
| Oval-30-SplitHollow | 3.19 | 1.4533 | 1.5006 (+0.0473) | 1.4533 (0) | −1.4531 | −1.5004 (−0.0473) | −1.4531 (0) |
| KiteUp | 4.0 | 1.6667 | 2.0000 (+0.3333) | 1.6667 (0) | −1.8889 | −2.0000 (−0.1111) | −1.8889 (0) |
| Heart-Left | 4.0 | 1.0050 | 1.0309 (+0.0259) | 1.0309 (+0.0259) | −1.8116 | −2.0000 (−0.1884) | −1.8116 (0) |
| Parallelogram-SplitHollow | 4.0 | 2.0000 | 2.0000 (0) | 2.0000 (0) | −1.9900 | −2.0000 (−0.0100) | −2.0000 (−0.0100) |

The bracketed figure is how far each rule's point is from the hand-placed
one. On every head, A puts the attachment on the outline's extreme on the
centre line. On the kite's apex, and below the heart's point, that leaves
the stem's corners hanging in the air. B matches six of the eight
hand-placed values to the fourth decimal. The other two are inside the
head, by 0.026 in the heart's cleft and by 0.01 on the parallelogram's
bottom edge. The hand-placed stems are also centred on x = 0, except the
heart's down stem, which is 0.0009 off.

**Recommended: B.** The operator's hand placement already follows it, and
a stem then always meets the notehead along its whole width. A is the
plan's own proposal and is simpler to state; on the oval and the
parallelogram the two differ by less than 0.05.

Either way:

- The crossings are found from the curves and lines themselves, as the
  side stems' extremes are, not from the path's command endpoints.
- Where no vertical in the stem's width (B), or the vertical x = 0 (A),
  crosses the outline, the stem goes to the notehead box's top (up) or
  bottom (down).
- **Side stems stay as the toolkit places `stem-up` and `stem-down`
  today:** the up stem at the outline's rightmost point, the down stem at
  its leftmost.
- A stem the file already has is kept where it is. Only a missing stem is
  placed.

## 2. Dialog

The Notehead Formatter's stem controls:

- **Stem placemarkers** (`--stem_placemarkers`) stays. It is off for a
  stemless notehead, and off removes every stem, named or not.
- **Stems to place** (`--stem_places`), under it:
  - *Side and middle* (`both`, the default)
  - *Side only* (`side`)
  - *Middle only* (`middle`)
  - *One unnamed pair (stem-up, stem-down)* (`unnamed`), which is the
    toolkit before 1.2.0.
- **This file's stem-up and stem-down are** (`--unnamed_pair`):
  - *Stop and ask* (`ask`, the default)
  - *Side stems* (`side`)
  - *Middle stems* (`middle`)

  With *Side stems* or *Middle stems*, the file's `stem-up` and
  `stem-down` take that place's names, each rect where it is, before the
  missing stems are generated. This is how a file from before 1.2.0 gains
  its four: open `Oval-30-SplitHollow-StemMiddle.svg`, choose *Middle
  stems*, and Apply. It keeps its hand-placed middle pair and gains a
  generated side pair.

A stem of a place not chosen is left alone when its pair is whole: *Side
only* on a file with four stems keeps the middle pair.

## 3. Colours

The two colour fields stay, **Stem-Up Color** and **Stem-Down Color**. Each
colours the up stems or the down stems of both places. A stem the file
already has keeps its own colour.

## 4. Disagree: a name and a position

A stem's position gives a reading of its place. Its centre x is compared
with the notehead box's centre line, x = 0, and with the box edge nearer
it. The reading is **side** when the centre is nearer that edge than the
centre line, and **middle** otherwise; exactly halfway reads middle.

When a named stem's reading is not its name, Apply draws a message, and
still formats the canvas. It renames nothing and moves nothing. The
message names the rect and both readings, for example:

> stem-up-side is named for the side, but its centre (x = 0.02) is nearer
> the notehead's centre line than its edge: it reads as a middle stem.
> Nothing was renamed or moved. If it is a middle stem, give it the id
> stem-up-middle.

The message follows the rename of section 2, so choosing *Side stems* for a
hand-placed middle pair says so.

## 5. What stops the run

Each stop names the rect and the fix, and changes nothing on the canvas.

| When | Message says |
|---|---|
| A named pair has one rect, and that place is not among those to place | which rect is missing, and to draw it, delete its partner, or choose a *Stems to place* that includes that place |
| `stem-up` or `stem-down` is in the file, a named place is chosen, and **This file's stem-up and stem-down are** is *Stop and ask* | that the file has the unnamed pair; to set **This file's stem-up and stem-down are** to *Side stems* or *Middle stems*, or to choose *One unnamed pair (stem-up, stem-down)* |
| Named stems are in the file and *One unnamed pair* is chosen | which named rects are there, and to choose a named place, or delete them |
| `stem-minim-up` or `stem-minim-down` is in a file whose stems are, or are about to be, named | that the minim pair goes with the unnamed pair only; to delete it or choose *One unnamed pair (stem-up, stem-down)* |

The stops apply before anything is renamed or generated. The existing stops
still hold: a stem that is not a `<rect>`, and a minim pair with one rect.

## 6. The `.ly` defines

One define for each stem rect in the file, named from its id as today:
`<file>-notehead-stem-up-side`, `-stem-down-side`, `-stem-up-middle`,
`-stem-down-middle`, in that order. A file with the unnamed pair writes
`-stem-up`, `-stem-down` and the minim pair, as before. Each define is its
rect's attachment point: the bottom-centre of an up rect and the
top-centre of a down rect, as the Configurator's importer reads them.

## Approval

Approved by the operator on 2026-12-23, before any code changes:

- **Middle stems are placed by rule B**, across the stem's width, in place
  of the plan's rule A. The geometry step (`centre_line_crossings`) finds
  the crossings at any vertical x. Placement takes the lowest top crossing
  and the highest bottom crossing across the stem's width.
- Sections 2 to 6 are approved as written.
