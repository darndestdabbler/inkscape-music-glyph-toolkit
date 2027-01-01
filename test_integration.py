"""
Tier 2: Integration Tests — inkex.tester comparisons against frozen references
Tier 3: LilyPond Export Verification

LAYOUT:
  This file sits at the repository root beside music_glyph_toolkit.py and
  its two dialogs, music_glyph_toolkit_notehead.inx and
  music_glyph_toolkit_glyph.inx. The input fixture SVGs are in tests/; the frozen
  Tier 2 references are in tests/refs/, one .out file per fixture and
  argument set, named by inkex.tester.

RUN (from the repository root):
  python -m pytest -q test_integration.py

Tier 2 needs only `inkex`, which requirements-dev.txt installs from PyPI: no
Inkscape install. It skips, as a single placeholder test, only when `inkex`
is not importable.

REGENERATING THE REFERENCES (after an intended change to the output):
  EXPORT_COMPARE=3 python -m pytest -q test_integration.py   # overwrite all
  EXPORT_COMPARE=2 python -m pytest -q test_integration.py   # write missing ones
  Inspect the diff of tests/refs/, then run the suite again without
  EXPORT_COMPARE: it must pass. A run that writes a reference reports it as
  failed, so the plain run is the one that counts.
"""
import io
import os
import re
import sys
import math
import shlex
import shutil
import subprocess
import pytest

# ═══════════════════════════════════════════════════════════════════════════════
#  Path setup
# ═══════════════════════════════════════════════════════════════════════════════

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
FIXTURES_INPUT = os.path.join(TEST_DIR, "tests")

# music_glyph_toolkit.py sits beside this file
sys.path.insert(0, TEST_DIR)


# ═══════════════════════════════════════════════════════════════════════════════
#  Tier 2: inkex.tester integration tests
# ═══════════════════════════════════════════════════════════════════════════════

# Guard: only define Tier 2 tests if inkex is available
try:
    import inkex
    from inkex.tester import ComparisonMixin, TestCase
    HAS_INKEX = True
except ImportError:
    HAS_INKEX = False

if HAS_INKEX:
    from music_glyph_toolkit import MusicGlyphToolkit

    NOTEHEAD_ARGS = ("--active_tab=tab_notehead", "--nh_semitones=2.0",
                     "--round_decimals=3", "--stem_places=unnamed")
    GLYPH_ARGS = ("--active_tab=tab_glyph", "--glyph_semitones=4.0",
                  "--round_decimals=3")

    class _Tier2(TestCase):
        """Runs the extension; the references are in tests/refs/."""
        effect_class = MusicGlyphToolkit

        @classmethod
        def datadir(cls):
            return FIXTURES_INPUT

    class TestNoteheadBasic(ComparisonMixin, _Tier2):
        """Run notehead formatter on a basic elliptical notehead."""
        compare_file = [os.path.join(FIXTURES_INPUT, "notehead_basic.svg")]
        comparisons = [NOTEHEAD_ARGS]

    class TestNoteheadHollow(ComparisonMixin, _Tier2):
        """Notehead + hollow cutout processing."""
        compare_file = [os.path.join(FIXTURES_INPUT, "notehead_hollow.svg")]
        comparisons = [NOTEHEAD_ARGS]

    class TestNoteheadArcs(ComparisonMixin, _Tier2):
        """Notehead with arc commands — tests A→C conversion."""
        compare_file = [os.path.join(FIXTURES_INPUT, "notehead_arcs.svg")]
        comparisons = [NOTEHEAD_ARGS]

    class TestNoteheadMinim(ComparisonMixin, _Tier2):
        """Notehead with the minim stem pair, which sets the full view's bounds."""
        compare_file = [os.path.join(FIXTURES_INPUT, "notehead_minim.svg")]
        comparisons = [NOTEHEAD_ARGS]

    class TestGlyphMixed(ComparisonMixin, _Tier2):
        """General glyph with mixed dirty commands (S, Q, T, H, V, A, relative)."""
        compare_file = [os.path.join(FIXTURES_INPUT, "glyph_mixed_commands.svg")]
        comparisons = [GLYPH_ARGS]

    class TestGlyphMultipath(ComparisonMixin, _Tier2):
        """Multi-path glyph — collective bbox, Bug 1 regression (chained S)."""
        compare_file = [os.path.join(FIXTURES_INPUT, "glyph_multipath.svg")]
        comparisons = [GLYPH_ARGS]

    class TestDifferentSemitones(ComparisonMixin, _Tier2):
        """Different semitone heights produce different scaling."""
        compare_file = [os.path.join(FIXTURES_INPUT, "notehead_basic.svg")]
        comparisons = [
            ("--active_tab=tab_notehead", "--nh_semitones=3.0",
             "--round_decimals=3", "--stem_places=unnamed"),
        ]

    class TestStemPlacesOnUnformattedDiamond(ComparisonMixin, _Tier2):
        """Each choice of Stems to place on a notehead never formatted."""
        compare_file = [os.path.join(FIXTURES_INPUT, "diamond_unformatted.svg")]
        comparisons = [("--active_tab=tab_notehead", f"--stem_places={places}")
                       for places in ("both", "side", "middle", "unnamed")]

    class TestStemPlacesOnFormattedDiamond(ComparisonMixin, _Tier2):
        """The diamond as 1.1.0 formats it, with stem-up and stem-down: kept
        unnamed, or named for a place and the missing stems generated."""
        compare_file = [os.path.join(FIXTURES_INPUT, "diamond_formatted.svg")]
        comparisons = [("--active_tab=tab_notehead", f"--stem_places={places}",
                        f"--unnamed_pair={pair}")
                       for places, pair in (("unnamed", "ask"), ("both", "side"),
                                            ("side", "side"), ("middle", "side"))]

else:
    # Placeholder so pytest doesn't silently skip everything
    class TestTier2NotAvailable:
        def test_tier2_skipped(self):
            pytest.skip(
                "Tier 2 skipped: inkex is not importable. "
                "Install it with: python -m pip install -r requirements-dev.txt"
            )


# ═══════════════════════════════════════════════════════════════════════════════
#  Tier 3: LilyPond Export Verification (no Inkscape needed)
# ═══════════════════════════════════════════════════════════════════════════════
#
#  Some of these tests exercise format_scheme() on the `d` attributes of the
#  fixture SVGs; the rest run the extension itself (Update, then the LilyPond
#  export) and read what it wrote. Those need inkex, and skip without it.
# ═══════════════════════════════════════════════════════════════════════════════

# Without inkex, a stub lets the pure pipeline functions import, so the
# tests that need only them still run
import types
if not HAS_INKEX:
    _mock = types.ModuleType("inkex")
    _mock.EffectExtension = type("EffectExtension", (), {})
    _mock.PathElement = type("PathElement", (), {})
    _mock.Boolean = bool
    _mock.AbortExtension = Exception
    _mock.etree = None
    sys.modules.setdefault("inkex", _mock)

from music_glyph_toolkit import (parse_and_normalize, format_scheme, format_svg_d,
                                 check_file, check_glyph_svg)

requires_inkex = pytest.mark.skipif(not HAS_INKEX, reason="inkex is not importable")

# The toolkit before 1.2.0: one unnamed pair, stem-up and stem-down
UNNAMED = "--stem_places=unnamed"


def _run(svg_path, *args):
    """Run the extension on svg_path with args; return the output document root."""
    out = io.BytesIO()
    MusicGlyphToolkit().run([*args, str(svg_path)], output=out)
    with open(svg_path, "rb") as f:
        # inkex writes nothing when the document is unchanged
        return inkex.load_svg(io.BytesIO(out.getvalue() or f.read())).getroot()


def _wrapped(d):
    """The data-lilypond-* value for a path d."""
    return f"'(\n{format_scheme(parse_and_normalize(d))})"


def _lilypond_attrs(doc):
    """{(element id, attribute): value} for every data-lilypond-* attribute in doc."""
    return {(e.get("id"), k): v for e in doc.iter() for k, v in e.attrib.items()
            if k.startswith("data-lilypond-")}


def _read_svg_path_ds(svg_path, exclude_ids=None):
    """Extract (id, d) pairs from an SVG file using simple regex (no lxml needed)."""
    exclude_ids = exclude_ids or set()
    with open(svg_path, encoding="utf-8") as f:
        content = f.read()
    # Match <path id="..." d="..."/> — good enough for our clean fixtures
    pattern = re.compile(
        r'<path\s[^>]*?id="([^"]*)"[^>]*?d="([^"]*)"', re.DOTALL
    )
    results = []
    for m in pattern.finditer(content):
        pid, d = m.group(1), m.group(2)
        if pid not in exclude_ids:
            results.append((pid, d))
    return results


class TestLilyPondSchemeOutput:
    """Verify format_scheme produces valid LilyPond Scheme syntax."""

    @pytest.fixture
    def notehead_scheme(self):
        """Parse the export fixture's notehead and format as Scheme."""
        fixture = os.path.join(FIXTURES_INPUT, "notehead_for_export.svg")
        paths = _read_svg_path_ds(fixture, exclude_ids={"stem-up", "stem-down"})
        assert len(paths) == 1
        pid, d = paths[0]
        assert pid == "notehead"
        cmds = parse_and_normalize(d)
        return format_scheme(cmds)

    def test_balanced_parens(self, notehead_scheme):
        """Every opening paren has a matching close."""
        assert notehead_scheme.count("(") == notehead_scheme.count(")")

    def test_valid_keywords(self, notehead_scheme):
        """Only allowed Scheme path keywords appear."""
        allowed = {"moveto", "lineto", "curveto", "closepath"}
        # Extract all keywords after opening parens
        keywords = re.findall(r"\((\w+)", notehead_scheme)
        for kw in keywords:
            assert kw in allowed, f"Unexpected Scheme keyword: {kw}"

    def test_moveto_present(self, notehead_scheme):
        assert "(moveto" in notehead_scheme

    def test_closepath_present(self, notehead_scheme):
        assert "(closepath)" in notehead_scheme

    def test_coordinates_scaled(self, notehead_scheme):
        """Coordinates should be in semitone units (÷100, ~1.0 range), not SVG units (~100 range)."""
        numbers = [float(n) for n in re.findall(r"[\d.]+", notehead_scheme)]
        for n in numbers:
            assert abs(n) < 10, (
                f"Coordinate {n} looks unscaled (expected /100 semitone range)"
            )

    def test_y_inversion(self, notehead_scheme):
        """The first segment, C 120 -55 66 -100 0 -100, is /100 with every Y negated."""
        first = next(line for line in notehead_scheme.split("\n") if "(curveto" in line)
        numbers = [float(n) for n in re.findall(r"-?[\d.]+", first)]
        assert numbers == [1.2, 0.55, 0.66, 1.0, 0.0, 1.0]

    def test_curveto_has_six_numbers(self, notehead_scheme):
        """Each curveto should have exactly 6 numeric arguments."""
        for line in notehead_scheme.split("\n"):
            if "(curveto" in line:
                numbers = re.findall(r"-?[\d.]+", line)
                assert len(numbers) == 6, f"curveto with wrong arg count: {line}"

    def test_moveto_has_two_numbers(self, notehead_scheme):
        for line in notehead_scheme.split("\n"):
            if "(moveto" in line:
                numbers = re.findall(r"-?[\d.]+", line)
                assert len(numbers) == 2, f"moveto with wrong arg count: {line}"


def _export(doc, tmp_path, monkeypatch, *args):
    """Apply on doc with 'Also export to LilyPond' ticked and tmp_path as
    home; return the .ly files it wrote. A failure aborts (SystemExit)."""
    svg = tmp_path / "updated.svg"
    svg.write_bytes(doc.tostring())
    # The export writes to ~/Desktop, or ~ when that does not exist
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    MusicGlyphToolkit().run(["--export_lilypond=true", *args, str(svg)], output=io.BytesIO())
    return sorted(tmp_path.glob("*.ly"))


@requires_inkex
class TestLilyPondExport:
    """Run Update on the minim fixture, then the real export, and read the .ly."""

    STEMS = ("stem-up", "stem-down", "stem-minim-up", "stem-minim-down")

    @pytest.fixture
    def exported(self, tmp_path, monkeypatch):
        """Return (the updated document, the exported .ly text)."""
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_minim.svg"), UNNAMED)
        _export(doc, tmp_path, monkeypatch, UNNAMED)
        return doc, (tmp_path / "notehead-minim.ly").read_text(encoding="utf-8")

    def test_header(self, exported):
        lines = exported[1].split("\n")
        assert lines[0] == '\\version "2.24.2"'
        assert lines[2] == "%% Generated from: notehead_minim.svg"
        assert lines[3].startswith("%% Coordinates:")
        assert lines[4].startswith("%% Usage:")

    def test_only_the_notehead_path_is_defined(self, exported):
        assert re.findall(r"#\(define (\S+)-path '\(", exported[1]) == ["notehead-minim-notehead"]

    def test_stem_defines_are_attachment_points(self, exported):
        """Bottom-centre of an up rect, top-centre of a down rect, /100 with Y inverted.

        Each number starts with a digit: Guile does not read a bare .9.
        """
        doc, ly = exported
        defines = {sid: (float(x), float(y)) for sid, x, y in re.findall(
            r"#\(define notehead-minim-notehead-(stem-[\w-]+) '\((-?\d[\d.]*) \. (-?\d[\d.]*)\)\)", ly)}
        assert sorted(defines) == sorted(self.STEMS)
        for sid in self.STEMS:
            elem = next(e for e in doc.iter() if e.get("id") == sid)
            x, y, w, h = (float(elem.get(a)) for a in ("x", "y", "width", "height"))
            px, py = x + w / 2, (y + h if sid.endswith("-up") else y)
            assert defines[sid] == pytest.approx((px / 100, -py / 100), abs=1e-4), sid

    def test_minim_defines(self, exported):
        """The fixture's minim rects meet the notehead at (90, -10) and (-90, 10)."""
        ly = exported[1]
        assert "#(define notehead-minim-notehead-stem-minim-up '(0.9 . 0.1))" in ly
        assert "#(define notehead-minim-notehead-stem-minim-down '(-0.9 . -0.1))" in ly


STEM_DEFINE = re.compile(r"#\(define notehead-basic-notehead-(stem-[\w-]+) '\((-?\d[\d.]*) \. (-?\d[\d.]*)\)\)")


@requires_inkex
class TestNamedStemDefines:
    """One define for each stem rect, named from its id: side up, side down,
    middle up, middle down; an unnamed file's .ly as before."""

    FIXTURE = os.path.join(FIXTURES_INPUT, "notehead_basic.svg")

    def _ly(self, tmp_path, monkeypatch, places):
        doc = _run(self.FIXTURE, f"--stem_places={places}")
        _export(doc, tmp_path, monkeypatch, f"--stem_places={places}")
        return doc, (tmp_path / "notehead-basic.ly").read_text(encoding="utf-8")

    @pytest.mark.parametrize("places,ids", [
        ("both", ["stem-up-side", "stem-down-side", "stem-up-middle", "stem-down-middle"]),
        ("side", ["stem-up-side", "stem-down-side"]),
        ("middle", ["stem-up-middle", "stem-down-middle"]),
        ("unnamed", ["stem-up", "stem-down"]),
    ])
    def test_defines_in_order_at_attachment_points(self, places, ids, tmp_path, monkeypatch):
        doc, ly = self._ly(tmp_path, monkeypatch, places)
        defines = STEM_DEFINE.findall(ly)
        assert [sid for sid, _, _ in defines] == ids
        for sid, x, y in defines:
            elem = next(e for e in doc.iter() if e.get("id") == sid)
            rx, ry, w, h = (float(elem.get(a)) for a in ("x", "y", "width", "height"))
            py = ry + h if "-up" in sid else ry
            assert (float(x), float(y)) == pytest.approx(((rx + w / 2) / 100, -py / 100), abs=1e-4), sid

    def test_unnamed_file_exports_as_before(self, tmp_path, monkeypatch):
        """The unnamed pair's defines, as 1.1.0 writes them for notehead_basic."""
        _, ly = self._ly(tmp_path, monkeypatch, "unnamed")
        tail = ly[ly.index("#(define notehead-basic-notehead-stem-up "):]
        assert tail == ("#(define notehead-basic-notehead-stem-up '(0.6389 . -0.0))\n"
                        "#(define notehead-basic-notehead-stem-down '(-0.6389 . -0.0))\n")


@requires_inkex
class TestLilyPondExportFile:
    """What the export writes, and does not write, for awkward document names and failures."""

    def _export_named(self, docname, tmp_path, monkeypatch):
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_basic.svg"))
        doc.set("sodipodi:docname", docname)
        return _export(doc, tmp_path, monkeypatch)

    def test_non_ascii_name_exports_as_utf8(self, tmp_path, monkeypatch):
        written = self._export_named("音符.svg", tmp_path, monkeypatch)
        assert [p.name for p in written] == ["music-glyph.ly"]
        lines = written[0].read_bytes().decode("utf-8").split("\n")
        assert lines[2] == "%% Generated from: 音符.svg"
        assert "#(define music-glyph-notehead-path '(" in lines

    def test_newline_in_name_stays_in_the_comment(self, tmp_path, monkeypatch):
        written = self._export_named('evil\n#(ly:message "ran")\r\n.svg', tmp_path, monkeypatch)
        lines = written[0].read_text(encoding="utf-8").split("\n")
        assert lines[2] == '%% Generated from: evil#(ly:message "ran").svg'
        assert lines[3].startswith("%% Coordinates:")

    def test_failed_apply_writes_no_file(self, tmp_path, monkeypatch, capsys):
        """A minim pair with one stem stops the Apply, and with it the export."""
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_basic.svg"), UNNAMED)
        inkex.etree.SubElement(doc.getElementById("layer1"), inkex.addNS("rect", "svg"),
                               {"id": "stem-minim-up", "x": "50", "y": "-380",
                                "width": "20", "height": "350"})
        with pytest.raises(SystemExit):
            _export(doc, tmp_path, monkeypatch, UNNAMED)
        assert "Missing minim stem placemarker: stem-minim-down" in capsys.readouterr().err
        assert list(tmp_path.glob("*.ly")) == []

    def test_write_failure_leaves_no_file(self, tmp_path, monkeypatch):
        """A write that fails after the file is opened (a full disk) leaves no empty .ly."""
        import music_glyph_toolkit

        class FullDisk:
            def __init__(self, f):
                self.f = f
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                self.f.close()
            def write(self, data):
                raise OSError(28, "No space left on device")

        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_basic.svg"))
        real_open = open
        monkeypatch.setattr(music_glyph_toolkit, "open",
                            lambda *a, **k: FullDisk(real_open(*a, **k)), raising=False)
        with pytest.raises(OSError):
            _export(doc, tmp_path, monkeypatch)
        assert list(tmp_path.glob("*.ly")) == []

    def test_readme_example_compiles(self, tmp_path, monkeypatch):
        """The README's make-path-stencil example, against a real export, compiles in LilyPond."""
        lilypond = shutil.which("lilypond")
        if lilypond is None:
            pytest.skip("lilypond is not on PATH")
        written = self._export_named("notehead_basic.svg", tmp_path, monkeypatch)
        monkeypatch.undo()  # LilyPond's fontconfig needs the real home
        with open(os.path.join(TEST_DIR, "README.md"), encoding="utf-8") as f:
            example = next(block for block in re.findall(r"```lilypond\n(.*?)```", f.read(), re.S)
                           if "make-path-stencil" in block)
        main = tmp_path / "readme-example.ly"
        main.write_text(f'\\version "2.24.2"\n\\include "{written[0].name}"\n{example}'
                        "\\markup \\stencil #my-notehead-stencil\n", encoding="utf-8")
        result = subprocess.run([lilypond, "--silent", main.name], cwd=tmp_path,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert "error" not in result.stderr.lower(), result.stderr
        assert (tmp_path / "readme-example.pdf").exists()


@requires_inkex
class TestOneApplyUpdatesAndExports:
    """One Apply formats the canvas and, ticked, writes the .ly from it."""

    def test_unformatted_file_is_updated_and_exported(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        out = io.BytesIO()
        MusicGlyphToolkit().run(["--export_lilypond=true", UNNAMED,
                                 os.path.join(FIXTURES_INPUT, "notehead_minim.svg")], output=out)
        doc = inkex.load_svg(io.BytesIO(out.getvalue())).getroot()
        # The canvas is the formatted one, kept: the same as an Update alone
        alone = io.BytesIO()
        MusicGlyphToolkit().run([UNNAMED, os.path.join(FIXTURES_INPUT, "notehead_minim.svg")], output=alone)
        assert out.getvalue() == alone.getvalue()
        assert doc.getElementById("stem-up") is not None
        ly = tmp_path / "notehead-minim.ly"
        notehead = doc.getElementById("notehead")
        assert f"#(define notehead-minim-notehead-path '(\n{format_scheme(parse_and_normalize(notehead.get('d')))}" \
            in ly.read_text(encoding="utf-8")
        assert f"LilyPond file saved to:\n{ly}" in capsys.readouterr().err

    def test_chosen_lilypond_path(self, tmp_path, monkeypatch):
        chosen = tmp_path / "out" / "chosen.ly"
        chosen.parent.mkdir()
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_basic.svg"))
        assert _export(doc, tmp_path, monkeypatch, f"--lilypond_path={chosen}") == []
        assert "#(define notehead-basic-notehead-path '(" in chosen.read_text(encoding="utf-8")

    def test_unticked_writes_no_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        _run(os.path.join(FIXTURES_INPUT, "notehead_basic.svg"))
        assert list(tmp_path.rglob("*.ly")) == []

    def test_glyph_mode_writes_no_stem_defines(self, tmp_path, monkeypatch):
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_hollow.svg"), "--active_tab=tab_glyph")
        written = _export(doc, tmp_path, monkeypatch, "--active_tab=tab_glyph")
        ly = written[0].read_text(encoding="utf-8")
        assert "-notehead-path '(" in ly and "-hollow-path '(" in ly
        assert "stem-" not in ly


@requires_inkex
class TestDialogCombinations:
    """Every combination of the dialogs' choices, on the tutorial's diamond as
    Inkscape saves it (relative commands, a layer transform) and on its
    formatted result: Apply never aborts, formats, exports exactly when
    ticked, and a repeat changes nothing."""

    FIXTURE = os.path.join(FIXTURES_INPUT, "diamond_unformatted.svg")
    LY_NAME = "diamond-unformatted.ly"
    MCLZ = re.compile(r"[MCLZ\d .eE+-]*")

    @staticmethod
    def _apply(svg_bytes, tmp_path, monkeypatch, args):
        """Apply on svg_bytes with a home that has no Desktop; return the
        document Inkscape keeps and the .ly files written."""
        home = tmp_path / "home"
        shutil.rmtree(home, ignore_errors=True)
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        svg = tmp_path / "diamond_unformatted.svg"
        svg.write_bytes(svg_bytes)
        out = io.BytesIO()
        MusicGlyphToolkit().run([*args, str(svg)], output=out)  # an abort raises SystemExit
        return out.getvalue() or svg_bytes, sorted(home.rglob("*.ly"))

    @pytest.mark.parametrize("places", ["both", "side", "middle", "unnamed"])
    @pytest.mark.parametrize("data", ["true", "false"])
    @pytest.mark.parametrize("guidelines", ["true", "false"])
    @pytest.mark.parametrize("export", ["true", "false"])
    @pytest.mark.parametrize("tab", ["tab_notehead", "tab_glyph"])
    @pytest.mark.parametrize("formatted", [False, True], ids=["unformatted", "formatted"])
    def test_combination(self, formatted, tab, export, guidelines, data, places, tmp_path, monkeypatch):
        args = (f"--active_tab={tab}", f"--export_lilypond={export}",
                f"--show_guidelines={guidelines}", f"--include_lilypond_data={data}",
                f"--stem_places={places}")
        with open(self.FIXTURE, "rb") as f:
            source = f.read()
        if formatted:
            source = self._apply(source, tmp_path, monkeypatch,
                                 (f"--active_tab={tab}", f"--stem_places={places}"))[0]

        result, written = self._apply(source, tmp_path, monkeypatch, args)

        doc = inkex.load_svg(io.BytesIO(result)).getroot()
        bbox = doc.getElementById("notehead").bounding_box(True)
        assert (bbox.center.x, bbox.center.y) == pytest.approx((0.0, 0.0), abs=0.01)
        for path in doc.descendants().filter(inkex.PathElement):
            assert self.MCLZ.fullmatch(path.get("d")), path.get("id")

        if export == "true":
            assert [p.name for p in written] == [self.LY_NAME]
            ly = written[0].read_text(encoding="utf-8")
            assert "#(define diamond-unformatted-notehead-path '(" in ly
            # An up stem define for each place placed, in notehead mode only
            ups = re.findall(r"-(stem-up(?:-side|-middle)?) '\(", ly)
            expected = {"both": ["stem-up-side", "stem-up-middle"], "side": ["stem-up-side"],
                        "middle": ["stem-up-middle"], "unnamed": ["stem-up"]}[places]
            assert ups == (expected if tab == "tab_notehead" else [])
        else:
            assert written == []

        assert self._apply(result, tmp_path, monkeypatch, args)[0] == result
        assert check_glyph_svg(inkex.etree.fromstring(result)) == []


# Every Tier 2 reference is a file the formatter wrote, except an empty one:
# inkex writes nothing when Apply changes nothing
REFERENCES = sorted(name for name in os.listdir(os.path.join(FIXTURES_INPUT, "refs"))
                    if os.path.getsize(os.path.join(FIXTURES_INPUT, "refs", name)))


@requires_inkex
class TestCheckPassesEveryReference:
    """The check finds no fault in any file the formatter has written."""

    @pytest.mark.parametrize("name", REFERENCES)
    def test_reference_keeps_format_1(self, name):
        assert check_file(os.path.join(FIXTURES_INPUT, "refs", name)) == []


EXAMPLES = os.path.join(TEST_DIR, "examples")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def readme_commands(markdown):
    """Every toolkit command in Markdown text's bash blocks, indented (in a
    list) or not, split as a shell would."""
    blocks = re.findall(r"^[ \t]*```bash\n(.*?)^[ \t]*```", markdown, re.DOTALL | re.MULTILINE)
    lines = [line.strip() for block in blocks for line in block.splitlines()]
    return [shlex.split(line) for line in lines
            if line.startswith("python music_glyph_toolkit.py ")]


def run_command(argv, **replace):
    """Run a README command from the repository root, as written but for the
    interpreter and any argument in replace; return the finished process."""
    argv = [sys.executable] + [replace.get(a, a) for a in argv[1:]]
    return subprocess.run(argv, cwd=TEST_DIR, capture_output=True, timeout=120)


def run_commands(commands, tmp_path):
    """Run commands in order, as run_command does, each file one writes
    (--output, --lilypond_path) going to tmp_path, where a later command
    reads it. Each must exit with 0, and every SVG written keep format 1.
    Return {the name as written: where it went}."""
    written = {}
    for argv in commands:
        replace = {}
        for arg in argv[1:]:
            name, _, value = arg.partition("=")
            if name in ("--output", "--lilypond_path"):
                written[value] = tmp_path / value
                replace[arg] = f"{name}={written[value]}"
            elif arg in written:
                replace[arg] = str(written[arg])
        done = run_command(argv, **replace)
        assert done.returncode == 0, (argv, done.stderr.decode(errors="replace"))
        for value in written:
            assert written[value].is_file(), value
            if value.endswith(".svg"):
                assert check_file(written[value]) == [], value
    return written


EXAMPLE_COMMANDS = [c for c in readme_commands(read_text(os.path.join(EXAMPLES, "README.md")))
                    if "--check" not in c]


@requires_inkex
class TestExamples:
    """Each example is what its command in examples/README.md makes of its
    drawing, byte for byte, and keeps format 1."""

    def test_every_example_has_its_command(self):
        outputs = sorted(a.split("=", 1)[1] for c in EXAMPLE_COMMANDS for a in c
                         if a.startswith("--output="))
        assert outputs == sorted(f"examples/{n}" for n in os.listdir(EXAMPLES)
                                 if n.endswith("-formatted.svg"))
        assert len(outputs) == 7

    @pytest.mark.parametrize("argv", EXAMPLE_COMMANDS, ids=lambda c: c[-1])
    def test_command_makes_the_example_again(self, argv, tmp_path):
        output = next(a for a in argv if a.startswith("--output="))
        made = tmp_path / os.path.basename(output)
        done = run_command(argv, **{output: f"--output={made}"})
        assert done.returncode == 0, done.stderr.decode(errors="replace")
        committed = os.path.join(TEST_DIR, output.split("=", 1)[1])
        with open(committed, "rb") as f:
            assert made.read_bytes() == f.read()
        assert check_file(committed) == []


README_COMMANDS = readme_commands(
    read_text(os.path.join(TEST_DIR, "README.md")).split("## From the command line\n", 1)[1]
    .split("\n## ", 1)[0])


@requires_inkex
class TestReadmeCommandLine:
    """Every command in the README's From the command line section runs as
    written, from the repository root, but for the files it writes, which go
    to a temporary folder (and are read from there by a later command)."""

    def test_the_section_shows_both_formatters_the_export_and_the_check(self):
        args = {a.split("=", 1)[0] for c in README_COMMANDS for a in c}
        assert {"--active_tab", "--nh_semitones", "--glyph_semitones", "--stem_places",
                "--unnamed_pair", "--stem_placemarkers", "--output", "--export_lilypond",
                "--lilypond_path", "--check"} <= args

    def test_every_command_runs(self, tmp_path):
        written = run_commands(README_COMMANDS, tmp_path)
        assert sorted(written) == ["clef-formatted.svg", "hollow-notehead-named.svg",
                                   "hollow-notehead-unnamed.svg", "solid-notehead-exported.svg",
                                   "solid-notehead-formatted.svg", "solid-notehead.ly",
                                   "stemless-notehead-formatted.svg"]

    def test_the_check_of_a_drawing_prints_the_faults_the_readme_shows(self):
        shown = [line for line in read_text(os.path.join(TEST_DIR, "README.md")).splitlines()
                 if line.startswith(("notehead: rule 4:", "layer1: rule 5:"))]
        done = run_command(["python", "music_glyph_toolkit.py", "--check",
                            "examples/solid-notehead.svg"])
        assert done.returncode == 1
        assert len(shown) == 2
        assert set(shown) <= set(done.stdout.decode().splitlines())


DOC_PAGES = ["README.md", "docs/tutorial.md", "docs/glyph-svg-format.md", "docs/using-with-ai.md"]
REPO_URL = re.compile(r"https://github\.com/darndestdabbler/inkscape-music-glyph-toolkit/(?:blob|tree)/main/([^#]*)(#.*)?$")


def _without_code_blocks(markdown):
    """Markdown text without its fenced code blocks."""
    return re.sub(r"^[ \t]*```.*?^[ \t]*```", "", markdown, flags=re.DOTALL | re.MULTILINE)


def _prose(markdown):
    """Markdown text without its fenced code blocks and inline code."""
    return re.sub(r"`[^`\n]*`", "", _without_code_blocks(markdown))


def heading_anchors(markdown):
    """The anchors GitHub gives the headings of Markdown text."""
    anchors, seen = set(), {}
    for heading in re.findall(r"^#{1,6} +(.*?)[ #]*$", _without_code_blocks(markdown), re.MULTILINE):
        slug = re.sub(r"[^\w\- ]", "", heading.replace("`", "").lower()).replace(" ", "-")
        n = seen.get(slug, 0)
        seen[slug] = n + 1
        anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


def page_links(page):
    """Every link and picture of a page outside its code, as (target, path
    in the repository or None, anchor or None); path None is an address
    outside the repository, which is not fetched."""
    text = _prose(read_text(os.path.join(TEST_DIR, page)))
    targets = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", text)
    targets += re.findall(r"<(https?://[^>\s]+)>", text)
    links = []
    for target in targets:
        own = REPO_URL.match(target)
        if own:
            path, anchor = own.group(1).rstrip("/"), (own.group(2) or "")[1:] or None
        elif re.match(r"[a-z]+:", target):
            links.append((target, None, None))
            continue
        else:
            rel, _, anchor = target.partition("#")
            anchor = anchor or None
            path = os.path.relpath(os.path.normpath(os.path.join(os.path.dirname(page), rel or
                                                                 os.path.basename(page))), ".")
        links.append((target, path.replace(os.sep, "/"), anchor))
    return links


class TestDocLinks:
    """Every link and picture in the README, the tutorial, the format's page
    and the AI guide leads to a file in the repository, and to a heading of
    it where the link names one. A github.com address of this repository's
    main branch counts as its path; other addresses are not fetched."""

    @pytest.mark.parametrize("page", DOC_PAGES)
    def test_every_link_leads_to_a_file_and_heading(self, page):
        links = page_links(page)
        assert any(path for _, path, _ in links)
        for target, path, anchor in links:
            if path is None:
                continue
            assert os.path.exists(os.path.join(TEST_DIR, path)), (page, target)
            if anchor:
                assert path.endswith(".md"), (page, target)
                assert anchor in heading_anchors(read_text(os.path.join(TEST_DIR, path))), \
                    (page, target)

    def test_the_tutorial_shows_every_picture_the_script_makes(self):
        shown = {path for _, path, _ in page_links("docs/tutorial.md")
                 if path and path.startswith("docs/images/")}
        assert shown == {f"docs/images/tutorial/{n}"
                         for n in os.listdir(os.path.join(TEST_DIR, "docs", "images", "tutorial"))}

    def test_anchors_are_github_s(self):
        assert heading_anchors("## Pre-Requisites & Safety \n### Install\n### Install\n"
                               "### Rule 6: one `notehead`, at most one `hollow`\n") == {
            "pre-requisites--safety", "install", "install-1",
            "rule-6-one-notehead-at-most-one-hollow"}


@requires_inkex
class TestDocCommands:
    """Every toolkit command that the README, the tutorial, the format's page
    and the AI guide give in a bash block runs from the repository root, in
    the page's order, each file it writes going to a temporary folder."""

    @pytest.mark.parametrize("page", DOC_PAGES)
    def test_every_command_runs(self, page, tmp_path):
        commands = readme_commands(read_text(os.path.join(TEST_DIR, page)))
        assert commands, page
        run_commands(commands, tmp_path)


def _rect_attrs(doc, sid):
    """A stem rect's x, y, width and height, as the file spells them."""
    elem = next(e for e in doc.iter() if e.get("id") == sid)
    return tuple(elem.get(a) for a in ("x", "y", "width", "height"))


@requires_inkex
class TestRenameTheOperatorsMiddlePairs:
    """A file from before 1.2.0 with a hand-placed middle pair gains its four:
    'This file's stem-up and stem-down are' Middle stems, and Apply."""

    # The operator's files in D:\notehead-configs, copied unchanged, at their own height
    FILES = [("oval_split_hollow_stem_middle.svg", "3.19"), ("heart_left_stem_middle.svg", "4.0")]

    def _apply(self, name, semitones, pair, capsys):
        path = os.path.join(FIXTURES_INPUT, name)
        source = inkex.load_svg(path).getroot()
        doc = _run(path, f"--nh_semitones={semitones}", "--stem_places=both", f"--unnamed_pair={pair}")
        return source, doc, capsys.readouterr().err

    @pytest.mark.parametrize("name,semitones", FILES)
    def test_middle_keeps_the_hand_placed_pair_and_adds_a_side_pair(self, name, semitones, capsys):
        source, doc, err = self._apply(name, semitones, "middle", capsys)
        assert _rect_attrs(doc, "stem-up-middle") == _rect_attrs(source, "stem-up")
        assert _rect_attrs(doc, "stem-down-middle") == _rect_attrs(source, "stem-down")
        ids = {e.get("id") for e in doc.iter()}
        assert {"stem-up-side", "stem-down-side"} <= ids
        assert not {"stem-up", "stem-down"} & ids
        assert "reads as" not in err

    @pytest.mark.parametrize("name,semitones", FILES)
    def test_side_says_the_pair_reads_as_middle(self, name, semitones, capsys):
        source, doc, err = self._apply(name, semitones, "side", capsys)
        assert _rect_attrs(doc, "stem-up-side") == _rect_attrs(source, "stem-up")
        for sid in ("stem-up-side", "stem-down-side"):
            assert f"{sid} is named for the side" in err
        assert "it reads as a middle stem. Nothing was renamed or moved." in err
        assert "give it the id stem-up-middle" in err


class TestLilyPondMixedCommandExport:
    """Verify that dirty SVG commands normalize correctly through to Scheme output."""

    def test_mixed_commands_produce_valid_scheme(self):
        fixture = os.path.join(FIXTURES_INPUT, "glyph_mixed_commands.svg")
        paths = _read_svg_path_ds(fixture)
        for pid, d in paths:
            cmds = parse_and_normalize(d)
            scheme = format_scheme(cmds)
            # Balanced parens
            assert scheme.count("(") == scheme.count(")")
            # Only valid keywords
            keywords = re.findall(r"\((\w+)", scheme)
            allowed = {"moveto", "lineto", "curveto", "closepath"}
            for kw in keywords:
                assert kw in allowed, f"Path '{pid}': unexpected keyword '{kw}'"
            # All coordinates in semitone range (÷100)
            numbers = [float(n) for n in re.findall(r"[\d.]+", scheme)]
            for n in numbers:
                assert abs(n) < 50, f"Path '{pid}': coordinate {n} looks unscaled"


# ═══════════════════════════════════════════════════════════════════════════════
#  Tier 3: data-lilypond-* Attribute Verification
# ═══════════════════════════════════════════════════════════════════════════════

def _read_svg_data_attrs(svg_path, element_id, attr_name):
    """Extract a data- attribute value from an SVG element by ID.
    
    Returns the attribute value string, or None if not found.
    """
    with open(svg_path, encoding="utf-8") as f:
        content = f.read()
    # Find element with matching id, then extract the data attribute
    # This handles multi-line attribute values (the LilyPond path data spans lines)
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return None
    # Search all elements (including namespaced)
    for elem in root.iter():
        eid = elem.get('id', '')
        if eid == element_id:
            return elem.get(attr_name)
    return None


class TestLilyPondDataAttributeRoundTrip:
    """Verify that data-lilypond-* attribute values match format_scheme output.
    
    These tests exercise the same path through parse_and_normalize → format_scheme
    that _embed_lilypond_data uses, verifying the round-trip produces consistent
    results for various shape types.
    """

    def test_ellipse_roundtrip(self):
        """Simple ellipse: parse → format_scheme → wrap matches re-parse → wrap."""
        d = "M 80 0 C 80 -56 44 -100 0 -100 C -44 -100 -80 -56 -80 0 C -80 56 -44 100 0 100 C 44 100 80 56 80 0 Z"
        cmds1 = parse_and_normalize(d)
        # Simulate what effect() does: normalize to SVG d, then re-parse for embedding
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        scheme1 = format_scheme(cmds1)
        scheme2 = format_scheme(cmds2)
        assert scheme1 == scheme2

    def test_kite_roundtrip(self):
        """Angular kite shape: all lineto commands survive round-trip."""
        d = "M 0 -100 L 80 0 L 0 100 L -80 0 Z"
        cmds1 = parse_and_normalize(d)
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        scheme1 = format_scheme(cmds1)
        scheme2 = format_scheme(cmds2)
        assert scheme1 == scheme2

    def test_mixed_curves_roundtrip(self):
        """Shape with both curves and lines survives round-trip."""
        d = "M 0 -100 C 44 -100 80 -56 80 0 L 0 100 L -80 0 C -80 -56 -44 -100 0 -100 Z"
        cmds1 = parse_and_normalize(d)
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        scheme1 = format_scheme(cmds1)
        scheme2 = format_scheme(cmds2)
        assert scheme1 == scheme2

    def test_hollow_roundtrip(self):
        """Hollow cutout path survives round-trip."""
        d = "M 50 0 C 50 -36 28 -64 0 -64 C -28 -64 -50 -36 -50 0 C -50 36 -28 64 0 64 C 28 64 50 36 50 0 Z"
        cmds1 = parse_and_normalize(d)
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        scheme1 = format_scheme(cmds1)
        scheme2 = format_scheme(cmds2)
        assert scheme1 == scheme2

    def test_wrapped_format_embeddable(self):
        """The wrapped format can be directly embedded in a #(define ...) block."""
        d = "M 80 0 C 80 -56 44 -100 0 -100 C -44 -100 -80 -56 -80 0 Z"
        cmds = parse_and_normalize(d)
        scheme = format_scheme(cmds)
        wrapped = f"'(\n{scheme})"
        # Should be valid as part of: #(define my-path '(...))
        define_str = f"#(define my-path {wrapped})"
        assert define_str.count("(") == define_str.count(")")


@requires_inkex
class TestLilyPondDataAttributes:
    """Run the effect and read the data-lilypond-* attributes it wrote."""

    def test_notehead_mode(self):
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_hollow.svg"), "--active_tab=tab_notehead")
        notehead, hollow = doc.getElementById("notehead"), doc.getElementById("hollow")
        assert _lilypond_attrs(doc) == {
            ("notehead", "data-lilypond-notehead"): _wrapped(notehead.get("d")),
            ("hollow", "data-lilypond-hollow"): _wrapped(hollow.get("d")),
        }

    def test_glyph_mode(self):
        doc = _run(os.path.join(FIXTURES_INPUT, "glyph_multipath.svg"), "--active_tab=tab_glyph")
        paths = list(doc.descendants().filter(inkex.PathElement))
        assert paths
        assert _lilypond_attrs(doc) == {(p.get("id"), "data-lilypond-glyph"): _wrapped(p.get("d"))
                                        for p in paths}

    def test_unchecked_writes_none(self):
        doc = _run(os.path.join(FIXTURES_INPUT, "notehead_hollow.svg"),
                   "--active_tab=tab_notehead", "--include_lilypond_data=false")
        assert _lilypond_attrs(doc) == {}

    @pytest.mark.parametrize("first, then", [("tab_notehead", "tab_glyph"),
                                             ("tab_glyph", "tab_notehead")])
    def test_rerun_in_other_mode_leaves_nothing_stale(self, first, then, tmp_path):
        """Update strips the attributes an earlier run wrote, in either mode."""
        fixture = os.path.join(FIXTURES_INPUT, "notehead_hollow.svg")
        svg = tmp_path / "first.svg"
        svg.write_bytes(_run(fixture, f"--active_tab={first}").tostring())
        rerun = _run(svg, f"--active_tab={then}")
        fresh = _run(fixture, f"--active_tab={then}")
        # The same attributes as a first run in that mode; values may differ by rounding
        assert set(_lilypond_attrs(rerun)) == set(_lilypond_attrs(fresh))

    @pytest.mark.parametrize("tab, fixture", [("tab_notehead", "notehead_hollow.svg"),
                                              ("tab_glyph", "glyph_multipath.svg")])
    def test_rerun_unchecked_strips_earlier_data(self, tab, fixture, tmp_path):
        """A re-run with the data unchecked removes what an earlier run wrote."""
        svg = tmp_path / "first.svg"
        first = _run(os.path.join(FIXTURES_INPUT, fixture), f"--active_tab={tab}")
        assert _lilypond_attrs(first)
        svg.write_bytes(first.tostring())
        rerun = _run(svg, f"--active_tab={tab}", "--include_lilypond_data=false")
        assert _lilypond_attrs(rerun) == {}

    def test_embedded_after_rounding(self):
        """The data is the Scheme of the rounded d: with 0 decimals the
        unrounded path would give different numbers."""
        doc = _run(os.path.join(FIXTURES_INPUT, "glyph_mixed_commands.svg"),
                   "--active_tab=tab_glyph", "--round_decimals=0")
        paths = list(doc.descendants().filter(inkex.PathElement))
        assert paths
        for p in paths:
            assert p.get("data-lilypond-glyph") == _wrapped(p.get("d")), p.get("id")

    @pytest.mark.parametrize("inx", ["music_glyph_toolkit_notehead.inx",
                                     "music_glyph_toolkit_glyph.inx"])
    def test_inx_has_checkbox(self, inx):
        """Each dialog includes the LilyPond data checkbox and the export tick box."""
        with open(os.path.join(TEST_DIR, inx), encoding="utf-8") as f:
            content = f.read()
        assert "include_lilypond_data" in content
        assert "Include LilyPond path data" in content
        assert "Also export to LilyPond (.ly)" in content

