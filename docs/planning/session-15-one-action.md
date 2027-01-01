# Session 15 design note: one action, two menu entries

**Status:** approved by the operator at planning, 2026-12-22.
**Version:** 1.1.0, because the dialog and the menu both change. Session 16
releases it.

## Why

On 2026-11-13 the operator ran **Action: Export to LilyPond (.ly)** on a
diamond notehead that the toolkit had never formatted. The export only
validates, so it refused: *"contains forbidden commands: l, m … Run the
Notehead or Glyph formatter first"*. A newcomer has no way to tell from that
message that "the formatter" means the other entry of the Action menu. The
operator then asked why the dialog has two actions at all, given that Update
is meant to be safe to run again.

## Idempotence

To check whether Update is safe to run twice, each fixture was run through
Update, the result was run through Update again, and the two saved documents
were compared byte for byte. The cases covered: a notehead with and without a
hollow, the minim stem pair, stems moved by hand between the runs, glyph
mode, and guidelines on and off.

**There was one difference.** On `notehead_arcs`, `glyph_mixed_commands` and
`glyph_multipath`, the second run changed the document width, the `viewBox`
and the guideline ends by 0.001. The first run measured the notehead's, or
the glyph's, bounding box *before* the paths were rounded to the chosen
decimals. The second run measured the rounded paths. A third run matched the
second.

**Fix:** both formatters round the paths, strict M/C/L/Z, straight after
centring and scaling and *before* they measure for the viewport, guidelines
and full view. A test runs Update twice over those cases and requires
identical bytes.

## One action

The **Action** menu goes. **Apply** always updates the canvas, and that is
safe to repeat: a notehead is re-centred and re-scaled only when it is not
already centred and scaled, and stems stay where the user put them.

- A tick box, **Also export to LilyPond (.ly)**, also writes the `.ly`,
  taken from the drawing that Apply has just updated.
- **Output path:** an output-file field. Left blank, the file goes where it
  always has: `<name>.ly` on the Desktop, or in the home folder when there
  is no Desktop.
- **Success** is reported as a message (`self.msg`), not an abort, so
  Inkscape keeps the update and tells the user where the file went. The old
  promise, "your SVG canvas was left unchanged", is no longer true and is
  gone.
- **Failure:** any failure, for example a stem placemarker that is not a
  rectangle, or a file that cannot be written, aborts the whole Apply.
  Inkscape then leaves the canvas exactly as it was, and no `.ly` is written.
- The export's validation (`validate_for_export`, `FORBIDDEN_COMMANDS`), the
  "run the formatter first" messages and the missing-stem check are removed.
  The export now always follows an Update, which leaves strict M/C/L/Z paths
  centred at 0,0 with both stems in place, so none of these checks can fail.

**Inference is moot.** Inference was only needed to guess which of two
actions the user meant. With one action there is nothing to guess: an
unformatted file is formatted, and then exported if the box is ticked.

The workflow becomes:

1. Apply. The drawing is formatted.
2. Move the stems in Inkscape if needed.
3. Tick **Also export to LilyPond (.ly)** and Apply again.

## Two menu entries

**Extensions › Music Typography** gets two entries in place of one dialog
with tabs:

| Entry | File | Settings shown |
|---|---|---|
| Notehead Formatter | `music_glyph_toolkit_notehead.inx` | height, stem placemarkers, stem colours |
| General Glyph Formatter | `music_glyph_toolkit_glyph.inx` | target height |

Both dialogs also show the shared settings: decimal places, guidelines,
LilyPond path data, the export tick box and the output file. Both entries
run the same `music_glyph_toolkit.py`.

Each `.inx` fixes its own mode with a hidden `active_tab` param
(`gui-hidden="true"`). The script's argument keeps that name, so its
interface does not change. With one dialog with tabs, the tab that happened
to be open when the user pressed Apply chose the mode; that trap is now
gone.

**Install and update text:** the extension is now **three** files: the two
`.inx` files and `music_glyph_toolkit.py`. Anyone updating from 1.0.x must
**delete the old `music_glyph_toolkit.inx`**. If it stays, the old
"Music Glyph Toolkit" entry remains in the menu, and it would run the new
script with arguments the script no longer accepts.

## Releases page

The README tells a newcomer to download the zip from the Releases page, but
no release has ever reached that page. The `packaging:` block declared a
`pack` and no `push`, and the zip's name was written out by hand, which is
why 1.0.2 shipped as `…-1.0.1.zip`.

- `pack` names the zip from `{version}`
  (`inkscape-music-glyph-toolkit-{version}.zip`), so the version is set only
  once, in `version.json`.
- `push` runs `python tools/github_release.py {artifact} {feed} {secret}`.
  - The feed is `https://api.github.com/repos/darndestdabbler/inkscape-music-glyph-toolkit`.
  - The secret is `DABBLER_GITHUB_TOKEN`, a token with `contents:write`. It
    must be set where session 16 runs.
  - **Why a script:** the router passes the credential only through argv.
    `gh release create` reads its token only from its environment. `curl`
    can take the token in argv, but it cannot chain the two calls a release
    needs: one to create the release, and one to upload the asset to the
    `upload_url` that the first call returns. The script uses only the
    standard library and makes both calls.
- The script creates the GitHub Release `v<version>` for the `HEAD` commit,
  and GitHub creates the tag. With a `push` declared, the router no longer
  makes the annotated tag itself, so from 1.1.0 the release tags are
  lightweight tags made by GitHub.
- 1.0.2 gets no release after the fact, because only a release session
  publishes. Session 16, 1.1.0, is the first release whose zip is on the
  page. Until then, the README says to take the files from the repository
  root.
