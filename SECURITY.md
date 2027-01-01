# Security

## What the extension touches

The Music Glyph Toolkit is one Python script, `music_glyph_toolkit.py`,
and the two Inkscape dialogs that run it. It:

- **reads and changes the SVG document open in Inkscape**, when you click
  **Apply**, and nothing else of Inkscape's;
- **writes the `.ly` file it is asked to write**, when **Also export to
  LilyPond (.ly)** is ticked: the file named in **LilyPond file**, or
  `<document name>.ly` on your Desktop when that is blank;
- **from the command line**, reads the SVG file it is given and writes the
  file `--output` names, or standard output; `--check` reads the file and
  writes nothing;
- **makes no network connection**, starts no other program, and keeps no
  settings of its own beyond what Inkscape keeps for its dialogs.

It runs with the rights of the person who runs it, in Inkscape's own
Python, so an SVG file from someone you do not trust is read by the same
`inkex` library that Inkscape's own extensions use.

## Supported versions

Only the latest release on the
[Releases page](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/releases)
is fixed. A fix ships as a new release.

## Reporting a fault privately

Please do not open a public issue for a security fault. Instead, either:

- use GitHub's private report: on the repository's **Security** tab,
  choose **Report a vulnerability**
  ([direct link](https://github.com/darndestdabbler/inkscape-music-glyph-toolkit/security/advisories/new)); or
- write to **darndestdabbler@gmail.com**.

Say what the fault is, which version it is in, and how to reproduce it: a
file that shows it, or the steps. You will have an answer as soon as the
maintainer can give one, and the fault is fixed, and credited if you wish,
in the release that closes it.
