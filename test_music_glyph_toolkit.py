"""
Tier 1 Unit Tests — Music Glyph Toolkit
Pure pytest tests that need inkex from PyPI (requirements-dev.txt), not Inkscape.
Tests: parse_and_normalize, format_svg_d, format_scheme, arc_to_curves, quadratic_to_cubic,
and the MusicGlyphToolkit extension itself, run on the SVG fixtures in tests/.
"""
import io
import json
import math
import os
import pathlib
import re
import pytest
import inkex

from music_glyph_toolkit import (
    MusicGlyphToolkit,
    GUIDELINES_LAYER_ID,
    FULL_VIEW_ID,
    NAMED_STEM_IDS,
    STEM_IDS,
    check_stem_choice,
    unnamed_pair_renames,
    stem_name_disagreement,
    parse_and_normalize,
    format_svg_d,
    format_scheme,
    arc_to_curves,
    _arc_to_beziers,
    quadratic_to_cubic,
    _cubic_axis_extremes,
    path_extreme_points,
    centre_line_crossings,
    middle_stem_ends,
    stem_place_from_position,
    parse_semitones,
    stem_attachment_point,
    stem_define,
    minim_stem_pair,
    check_glyph_svg,
    check_file,
    check_main,
    strict_mclz,
    parse_scheme_path,
    scheme_disagreement,
)

# ── Helpers ──────────────────────────────────────────────────────────────────

def approx_cmd(cmd_tuple, expected_tuple, rel=1e-6):
    """Assert a single (cmd, args) tuple matches within tolerance."""
    cmd, args = cmd_tuple
    exp_cmd, exp_args = expected_tuple
    assert cmd == exp_cmd, f"Command mismatch: {cmd} != {exp_cmd}"
    assert len(args) == len(exp_args), f"Arg count mismatch for {cmd}: {len(args)} != {len(exp_args)}"
    for i, (a, e) in enumerate(zip(args, exp_args)):
        assert a == pytest.approx(e, rel=rel), (
            f"{cmd} arg[{i}]: {a} != {e} (within rel={rel})"
        )


def approx_cmds(result, expected, rel=1e-6):
    """Assert full command lists match within tolerance."""
    assert len(result) == len(expected), (
        f"Command count mismatch: {len(result)} != {len(expected)}\n"
        f"  Got:      {result}\n  Expected: {expected}"
    )
    for i, (r, e) in enumerate(zip(result, expected)):
        approx_cmd(r, e, rel=rel)


# ═══════════════════════════════════════════════════════════════════════════════
#  parse_and_normalize
# ═══════════════════════════════════════════════════════════════════════════════

class TestParseBasicPassthrough:
    """Commands already in MCLZ absolute form pass through unchanged."""

    def test_m_l_z(self):
        result = parse_and_normalize("M 10 20 L 30 40 Z")
        approx_cmds(result, [
            ("M", [10, 20]),
            ("L", [30, 40]),
            ("Z", []),
        ])

    def test_cubic(self):
        result = parse_and_normalize("M 0 0 C 1 2 3 4 5 6 Z")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("C", [1, 2, 3, 4, 5, 6]),
            ("Z", []),
        ])

    def test_multiple_cubics(self):
        result = parse_and_normalize("M 0 0 C 1 2 3 4 5 6 C 7 8 9 10 11 12")
        assert len(result) == 3
        approx_cmd(result[2], ("C", [7, 8, 9, 10, 11, 12]))


class TestRelativeToAbsolute:
    """Relative commands (lowercase) convert to absolute."""

    def test_m_l(self):
        result = parse_and_normalize("m 10 20 l 5 5")
        approx_cmds(result, [
            ("M", [10, 20]),
            ("L", [15, 25]),
        ])

    def test_m_relative_then_absolute(self):
        result = parse_and_normalize("m 10 20 L 100 200")
        approx_cmds(result, [
            ("M", [10, 20]),
            ("L", [100, 200]),
        ])

    def test_relative_cubic(self):
        result = parse_and_normalize("M 10 10 c 1 2 3 4 5 6")
        approx_cmds(result, [
            ("M", [10, 10]),
            ("C", [11, 12, 13, 14, 15, 16]),
        ])

    def test_chained_relative_l(self):
        result = parse_and_normalize("M 0 0 l 10 0 10 0 10 0")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 0]),
            ("L", [20, 0]),
            ("L", [30, 0]),
        ])

    def test_relative_arc(self):
        result = parse_and_normalize("M 100 100 a 25 25 0 0 1 50 0")
        # Should produce curves ending at absolute (150, 100)
        last_cmd, last_args = result[-1]
        assert last_cmd == "C"
        assert last_args[-2] == pytest.approx(150, rel=1e-4)
        assert last_args[-1] == pytest.approx(100, rel=1e-4)


class TestHVExpansion:
    """H and V commands expand to L."""

    def test_absolute_h_v(self):
        result = parse_and_normalize("M 0 0 H 100 V 50")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [100, 0]),
            ("L", [100, 50]),
        ])

    def test_relative_h_v(self):
        result = parse_and_normalize("M 10 20 h 5 v 10")
        approx_cmds(result, [
            ("M", [10, 20]),
            ("L", [15, 20]),
            ("L", [15, 30]),
        ])

    def test_chained_h(self):
        result = parse_and_normalize("M 0 0 H 10 20 30")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 0]),
            ("L", [20, 0]),
            ("L", [30, 0]),
        ])

    def test_chained_v(self):
        result = parse_and_normalize("M 0 0 V 10 20 30")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [0, 10]),
            ("L", [0, 20]),
            ("L", [0, 30]),
        ])


class TestImplicitLineto:
    """Extra coordinate pairs after M/m become implicit L commands."""

    def test_implicit_l_after_M(self):
        result = parse_and_normalize("M 0 0 10 20 30 40")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 20]),
            ("L", [30, 40]),
        ])

    def test_implicit_l_after_m(self):
        result = parse_and_normalize("m 0 0 10 20 30 40")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 20]),
            ("L", [40, 60]),  # relative: (10+30, 20+40)
        ])

    def test_implicit_repeat_after_bare_numbers(self):
        """Numbers without a preceding command use last_command (implicit L after M)."""
        result = parse_and_normalize("M 0 0 L 10 10 20 20")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 10]),
            ("L", [20, 20]),
        ])


class TestZResetsCurrentPoint:
    """Z closes the subpath and resets current point to the subpath start."""

    def test_z_resets_for_relative(self):
        result = parse_and_normalize("M 10 10 L 20 20 Z l 5 0")
        approx_cmds(result, [
            ("M", [10, 10]),
            ("L", [20, 20]),
            ("Z", []),
            ("L", [15, 10]),  # relative to (10,10), not (20,20)
        ])

    def test_z_resets_for_next_m_relative(self):
        result = parse_and_normalize("M 10 10 L 50 50 Z m 5 5")
        approx_cmds(result, [
            ("M", [10, 10]),
            ("L", [50, 50]),
            ("Z", []),
            ("M", [15, 15]),  # relative to (10,10)
        ])


class TestSmoothCubic:
    """S/s smooth cubic — reflects CP2 of previous C/S over current point."""

    def test_s_after_c(self):
        result = parse_and_normalize("M 0 0 C 10 20 30 40 50 50 S 70 60 90 50")
        # Reflected CP1 = 2*(50,50) - (30,40) = (70, 60)
        approx_cmds(result, [
            ("M", [0, 0]),
            ("C", [10, 20, 30, 40, 50, 50]),
            ("C", [70, 60, 70, 60, 90, 50]),
        ])

    def test_s_after_non_cubic(self):
        """S after L: no reflection, CP1 = current point."""
        result = parse_and_normalize("M 0 0 L 50 50 S 70 60 90 50")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [50, 50]),
            ("C", [50, 50, 70, 60, 90, 50]),
        ])

    def test_s_chained_implicit_bug1(self):
        """Bug 1 regression test: chained implicit S after L.
        
        First S after L: no reflection (correct).
        Second implicit S: MUST reflect because last_command is now S.
        """
        result = parse_and_normalize("M 0 0 L 10 10 S 30 40 50 50 70 60 90 50")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("L", [10, 10]),
            ("C", [10, 10, 30, 40, 50, 50]),       # no reflection (after L)
            ("C", [70, 60, 70, 60, 90, 50]),        # reflected: 2*(50,50)-(30,40) = (70,60)
        ])

    def test_s_chained_implicit_after_c(self):
        """Chained implicit S after C — both segments should reflect."""
        result = parse_and_normalize("M 0 0 C 0 0 10 20 30 40 S 50 60 70 80 90 100 110 120")
        # First S: reflect (10,20) over (30,40) -> (50, 60)
        approx_cmd(result[2], ("C", [50, 60, 50, 60, 70, 80]))
        # Second S: reflect (50,60) over (70,80) -> (90, 100)
        approx_cmd(result[3], ("C", [90, 100, 90, 100, 110, 120]))

    def test_relative_s(self):
        result = parse_and_normalize("M 0 0 C 0 0 10 20 30 40 s 20 20 40 10")
        # Reflected CP1 = 2*(30,40) - (10,20) = (50, 60) [absolute]
        # CP2 = (30+20, 40+20) = (50, 60), end = (30+40, 40+10) = (70, 50)
        approx_cmd(result[2], ("C", [50, 60, 50, 60, 70, 50]))


class TestSmoothQuadratic:
    """T/t smooth quadratic — reflects control point of previous Q/T."""

    def test_t_after_q(self):
        result = parse_and_normalize("M 0 0 Q 50 100 100 0 T 200 0")
        # After Q: last_control = (50, 100), current = (100, 0)
        # Reflected control = 2*(100,0) - (50,100) = (150, -100)
        # Then quadratic_to_cubic with (100,0) (150,-100) (200,0)
        cmd, args = result[2]
        assert cmd == "C"
        # Verify endpoint
        assert args[4] == pytest.approx(200)
        assert args[5] == pytest.approx(0)

    def test_t_after_non_quadratic(self):
        """T after L: no reflection, control point = current point (degenerate)."""
        result = parse_and_normalize("M 0 0 L 100 0 T 200 0")
        cmd, args = result[2]
        assert cmd == "C"
        assert args[4] == pytest.approx(200)
        assert args[5] == pytest.approx(0)

    def test_t_chained_implicit_bug1(self):
        """Bug 1 regression for T: chained implicit T after L.
        
        First T after L: no reflection.
        Second implicit T: MUST reflect because last_command is now T.
        """
        result = parse_and_normalize("M 0 0 L 50 0 T 100 0 150 0")
        # First T after L: control = (50,0) [current point, no reflection]
        # -> cubic from (50,0) through ctrl(50,0) to (100,0) = straight line
        # Second T: last_control was (50,0), current is (100,0)
        # reflected = 2*(100,0) - (50,0) = (150, 0)
        # -> cubic from (100,0) through ctrl(150,0) to (150,0)
        assert len(result) == 4  # M, L, C, C
        assert result[2][0] == "C"
        assert result[3][0] == "C"
        # Second T endpoint
        assert result[3][1][4] == pytest.approx(150)
        assert result[3][1][5] == pytest.approx(0)

    def test_relative_t(self):
        result = parse_and_normalize("M 0 0 Q 50 100 100 0 t 100 0")
        # t 100 0 -> absolute endpoint (200, 0)
        cmd, args = result[2]
        assert cmd == "C"
        assert args[4] == pytest.approx(200)
        assert args[5] == pytest.approx(0)


class TestQuadraticToCubic:
    """Q/q quadratic Bézier elevated to cubic via 2/3 rule."""

    def test_q_to_c_known_values(self):
        result = parse_and_normalize("M 0 0 Q 50 100 100 0")
        approx_cmds(result, [
            ("M", [0, 0]),
            ("C", [
                100 / 3, 200 / 3,     # CP1: 0 + 2/3*(50-0), 0 + 2/3*(100-0)
                200 / 3, 200 / 3,     # CP2: 100 + 2/3*(50-100), 0 + 2/3*(100-0)
                100, 0                 # endpoint
            ]),
        ])

    def test_relative_q(self):
        result = parse_and_normalize("M 10 10 q 40 90 90 -10")
        # Absolute: control=(50,100), end=(100,0)
        approx_cmds(result, [
            ("M", [10, 10]),
            ("C", [
                10 + 2 / 3 * 40, 10 + 2 / 3 * 90,
                100 + 2 / 3 * (50 - 100), 0 + 2 / 3 * (100 - 0),
                100, 0,
            ]),
        ])

    def test_chained_q(self):
        """Multiple implicit Q segments."""
        result = parse_and_normalize("M 0 0 Q 25 50 50 0 75 50 100 0")
        assert len(result) == 3  # M, C, C
        assert result[1][0] == "C"
        assert result[2][0] == "C"
        assert result[2][1][4] == pytest.approx(100)
        assert result[2][1][5] == pytest.approx(0)


class TestArcConversion:
    """A/a arc commands convert to cubic Bézier approximations."""

    def test_semicircle(self):
        result = parse_and_normalize("M 0 0 A 25 25 0 0 1 50 0")
        # Semicircle r=25 from (0,0) to (50,0) — should produce 2 cubic segments
        # (pi radians, split at pi/2 each)
        assert result[0] == ("M", [0, 0])
        cubics = [r for r in result[1:] if r[0] == "C"]
        assert len(cubics) == 2
        # Final endpoint should be (50, 0)
        assert cubics[-1][1][-2] == pytest.approx(50, rel=1e-4)
        assert cubics[-1][1][-1] == pytest.approx(0, abs=1e-4)

    def test_quarter_circle(self):
        result = parse_and_normalize("M 25 0 A 25 25 0 0 1 0 25")
        cubics = [r for r in result[1:] if r[0] == "C"]
        assert len(cubics) == 1  # quarter arc = 1 segment
        assert cubics[0][1][-2] == pytest.approx(0, abs=1e-4)
        assert cubics[0][1][-1] == pytest.approx(25, rel=1e-4)

    def test_full_circle_two_arcs(self):
        """Full circle needs two arc commands (single arc can't close on itself)."""
        result = parse_and_normalize(
            "M 0 0 A 25 25 0 0 1 50 0 A 25 25 0 0 1 0 0"
        )
        cubics = [r for r in result if r[0] == "C"]
        assert len(cubics) == 4  # 2 semicircles × 2 segments each
        # Endpoint should return to origin
        assert cubics[-1][1][-2] == pytest.approx(0, abs=1e-3)
        assert cubics[-1][1][-1] == pytest.approx(0, abs=1e-3)

    def test_elliptical_arc(self):
        result = parse_and_normalize("M 0 0 A 50 25 0 0 1 100 0")
        cubics = [r for r in result if r[0] == "C"]
        assert len(cubics) >= 1
        assert cubics[-1][1][-2] == pytest.approx(100, rel=1e-4)
        assert cubics[-1][1][-1] == pytest.approx(0, abs=1e-4)

    def test_elliptical_arc_with_rotation(self):
        result = parse_and_normalize("M 0 0 A 50 25 45 0 1 100 0")
        cubics = [r for r in result if r[0] == "C"]
        assert len(cubics) >= 1
        assert cubics[-1][1][-2] == pytest.approx(100, rel=1e-4)
        assert cubics[-1][1][-1] == pytest.approx(0, abs=1e-3)

    def test_large_arc_flag(self):
        """large_arc=1 takes the long way around."""
        short = parse_and_normalize("M 0 0 A 25 25 0 0 1 50 0")
        long_ = parse_and_normalize("M 0 0 A 25 25 0 1 1 50 0")
        short_cubics = [r for r in short if r[0] == "C"]
        long_cubics = [r for r in long_ if r[0] == "C"]
        # Long arc should produce more segments (or different path)
        assert len(long_cubics) >= len(short_cubics)


class TestArcEdgeCases:
    """Edge cases for arc_to_curves directly."""

    def test_zero_radius(self):
        result = arc_to_curves(0, 0, 0, 25, 0, False, True, 50, 0)
        assert result == [("L", [50, 0])]

    def test_zero_rx(self):
        result = arc_to_curves(0, 0, 0, 25, 0, False, True, 50, 0)
        assert result == [("L", [50, 0])]

    def test_zero_ry(self):
        result = arc_to_curves(0, 0, 25, 0, 0, False, True, 50, 0)
        assert result == [("L", [50, 0])]

    def test_coincident_endpoints(self):
        result = arc_to_curves(10, 20, 25, 25, 0, False, True, 10, 20)
        assert result == []

    def test_negative_radii_treated_as_positive(self):
        result = arc_to_curves(0, 0, -25, -25, 0, False, True, 50, 0)
        assert len(result) > 0
        assert all(r[0] == "C" for r in result)
        assert result[-1][1][-2] == pytest.approx(50, rel=1e-4)
        assert result[-1][1][-1] == pytest.approx(0, abs=1e-4)


class TestArcCompactFlags:
    """L2: arc flags are read one character at a time; a bad flag stops the tool."""

    @pytest.mark.parametrize('compact, separated', [
        ('M 0 0 A 50 50 0 10100 0', 'M 0 0 A 50 50 0 1 0 100 0'),
        ('M 0 0 a1 1 0 0110 10', 'M 0 0 a 1 1 0 0 1 10 10'),
        ('M 0 0 A 50 50 0 1 0100 0', 'M 0 0 A 50 50 0 1 0 100 0'),
        ('M 0 0 A 50 50 0 01.5 0', 'M 0 0 A 50 50 0 0 1 .5 0'),
    ])
    def test_compact_flags_match_separated(self, compact, separated):
        result = parse_and_normalize(compact)
        assert len(result) > 1
        approx_cmds(result, parse_and_normalize(separated))

    @pytest.mark.parametrize('d', ['M 0 0 A 50 50 0 2 0 100 0',
                                   'M 0 0 A 50 50 0 1 -1 100 0',
                                   'M 0 0 A 50 50 0'])
    def test_bad_flag_raises(self, d):
        with pytest.raises(inkex.AbortExtension, match='not 0 or 1'):
            parse_and_normalize(d)

    def test_non_numeric_flag_raises(self):
        # Skipping the 'x' would read 100 as flag 1 then 00, and drop the arc
        with pytest.raises(inkex.AbortExtension, match="not SVG path syntax: 'x'"):
            parse_and_normalize('M 0 0 A 50 50 0 0 x 100 0')


class TestQuadraticToCubicDirect:
    """Direct tests of the quadratic_to_cubic helper."""

    def test_known_values(self):
        # Q from (0,0) ctrl (50,100) end (100,0)
        cx1, cy1, cx2, cy2, ex, ey = quadratic_to_cubic(0, 0, 50, 100, 100, 0)
        assert cx1 == pytest.approx(100 / 3)
        assert cy1 == pytest.approx(200 / 3)
        assert cx2 == pytest.approx(200 / 3)
        assert cy2 == pytest.approx(200 / 3)
        assert ex == pytest.approx(100)
        assert ey == pytest.approx(0)

    def test_straight_line(self):
        """Q with collinear control point produces a cubic straight line."""
        cx1, cy1, cx2, cy2, ex, ey = quadratic_to_cubic(0, 0, 50, 0, 100, 0)
        assert cy1 == pytest.approx(0)
        assert cy2 == pytest.approx(0)
        assert ey == pytest.approx(0)

    def test_symmetric(self):
        """Symmetric quadratic: CP1 and CP2 of cubic should be symmetric about midpoint."""
        cx1, cy1, cx2, cy2, ex, ey = quadratic_to_cubic(0, 0, 50, 100, 100, 0)
        mid_x = (cx1 + cx2) / 2
        mid_y = (cy1 + cy2) / 2
        assert mid_x == pytest.approx(50)
        assert mid_y == pytest.approx(200 / 3)


# ═══════════════════════════════════════════════════════════════════════════════
#  format_svg_d
# ═══════════════════════════════════════════════════════════════════════════════

class TestFormatSvgD:

    def test_basic_roundtrip(self):
        cmds = [("M", [10.0, 20.0]), ("L", [30.0, 40.0]), ("Z", [])]
        assert format_svg_d(cmds) == "M 10.0 20.0 L 30.0 40.0 Z"

    def test_rounding(self):
        cmds = [("M", [10.12345, 20.6789])]
        assert format_svg_d(cmds, decimals=2) == "M 10.12 20.68"

    def test_rounding_zero_decimals(self):
        cmds = [("M", [10.7, 20.3])]
        result = format_svg_d(cmds, decimals=0)
        assert result == "M 11.0 20.0"

    def test_cubic_formatting(self):
        cmds = [("C", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]
        assert format_svg_d(cmds) == "C 1.0 2.0 3.0 4.0 5.0 6.0"

    def test_z_no_trailing_space(self):
        cmds = [("M", [0.0, 0.0]), ("Z", [])]
        result = format_svg_d(cmds)
        assert result == "M 0.0 0.0 Z"
        assert not result.endswith(" ")

    def test_full_path(self):
        """Full parse → format round-trip produces clean output."""
        original = "M 0 0 L 100 0 L 100 100 L 0 100 Z"
        cmds = parse_and_normalize(original)
        result = format_svg_d(cmds, decimals=3)
        assert result == "M 0.0 0.0 L 100.0 0.0 L 100.0 100.0 L 0.0 100.0 Z"


# ═══════════════════════════════════════════════════════════════════════════════
#  format_scheme
# ═══════════════════════════════════════════════════════════════════════════════

class TestFormatScheme:

    def test_y_inversion(self):
        cmds = [("M", [0.0, 100.0])]
        result = format_scheme(cmds, scale=1.0)
        assert "(moveto 0.0 -100.0)" in result

    def test_scaling(self):
        cmds = [("M", [100.0, 200.0])]
        result = format_scheme(cmds, scale=0.01)
        assert "(moveto 1.0 -2.0)" in result

    def test_all_command_types(self):
        cmds = [
            ("M", [100.0, 200.0]),
            ("L", [300.0, 400.0]),
            ("C", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
            ("Z", []),
        ]
        result = format_scheme(cmds, scale=0.01)
        assert "(moveto" in result
        assert "(lineto" in result
        assert "(curveto" in result
        assert "(closepath)" in result

    def test_scaling_and_inversion_on_cubic(self):
        cmds = [("C", [100.0, 200.0, 300.0, 400.0, 500.0, 600.0])]
        result = format_scheme(cmds, scale=0.01, decimals=2)
        assert "(curveto 1.0 -2.0 3.0 -4.0 5.0 -6.0)" in result

    def test_default_scale_is_001(self):
        cmds = [("M", [100.0, 0.0])]
        result = format_scheme(cmds)
        assert "(moveto 1.0 -0.0)" in result or "(moveto 1.0 0.0)" in result

    def test_custom_decimals(self):
        cmds = [("M", [100.0, 333.3333])]
        result = format_scheme(cmds, scale=0.01, decimals=2)
        assert "(moveto 1.0 -3.33)" in result

    def test_indentation(self):
        """Each line is indented with 4 spaces."""
        cmds = [("M", [0.0, 0.0]), ("L", [100.0, 100.0]), ("Z", [])]
        result = format_scheme(cmds, scale=0.01)
        for line in result.split("\n"):
            if line:  # skip empty lines
                assert line.startswith("    ")

    def test_negative_y_becomes_positive(self):
        """SVG negative Y → LilyPond positive Y after negation."""
        cmds = [("M", [0.0, -100.0])]
        result = format_scheme(cmds, scale=0.01)
        assert "(moveto 0.0 1.0)" in result


# ═══════════════════════════════════════════════════════════════════════════════
#  End-to-end pipeline sanity checks
# ═══════════════════════════════════════════════════════════════════════════════

class TestEndToEnd:
    """Full pipeline: raw SVG d → parse_and_normalize → formatter."""

    def test_complex_path_to_svg(self):
        """Path using many command types normalizes to clean MCLZ."""
        d = "M 0 0 h 100 v 100 H 0 V 0 Z"
        cmds = parse_and_normalize(d)
        svg_d = format_svg_d(cmds, decimals=1)
        # Should be a 100×100 square
        assert "M 0.0 0.0" in svg_d
        assert "L 100.0 0.0" in svg_d
        assert "L 100.0 100.0" in svg_d
        assert "L 0.0 100.0" in svg_d
        assert "L 0.0 0.0" in svg_d
        assert svg_d.endswith("Z")

    def test_complex_path_to_scheme(self):
        """Path with Q and S normalizes and exports to Scheme with scaling."""
        d = "M 0 0 Q 50 100 100 0 S 150 100 200 0"
        cmds = parse_and_normalize(d)
        scheme = format_scheme(cmds, scale=0.01)
        assert "(moveto 0.0" in scheme
        assert "(curveto" in scheme
        assert "(closepath)" not in scheme  # no Z in input

    def test_only_mclz_in_output(self):
        """Regardless of input, output commands are only M, C, L, Z."""
        d = "M 0 0 Q 50 100 100 0 T 200 0 S 300 100 400 0 A 25 25 0 0 1 450 0 H 500 V 100 Z"
        cmds = parse_and_normalize(d)
        allowed = {"M", "C", "L", "Z"}
        for cmd, _ in cmds:
            assert cmd in allowed, f"Unexpected command {cmd} in normalized output"

    def test_svg_roundtrip_stability(self):
        """Normalizing an already-normalized path produces identical output."""
        d = "M 0 0 L 100 0 C 100 50 50 100 0 100 Z"
        cmds1 = parse_and_normalize(d)
        svg1 = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg1)
        svg2 = format_svg_d(cmds2, decimals=3)
        assert svg1 == svg2


# ═══════════════════════════════════════════════════════════════════════════════
#  data-lilypond-* attribute format and content
# ═══════════════════════════════════════════════════════════════════════════════

def _wrap_scheme(commands):
    """Replicate the wrapping logic used by _embed_lilypond_data."""
    scheme = format_scheme(commands)
    return f"'(\n{scheme})"


class TestLilypondDataWrappedFormat:
    """Verify the wrapped LilyPond path format used in data- attributes."""

    def test_wrapper_starts_with_quote_paren(self):
        cmds = parse_and_normalize("M 0 0 L 100 0 L 100 100 Z")
        wrapped = _wrap_scheme(cmds)
        assert wrapped.startswith("'(")

    def test_wrapper_ends_with_close_paren(self):
        cmds = parse_and_normalize("M 0 0 L 100 0 L 100 100 Z")
        wrapped = _wrap_scheme(cmds)
        assert wrapped.rstrip().endswith(")")

    def test_balanced_parens(self):
        cmds = parse_and_normalize("M 80 0 C 80 -56 44 -100 0 -100 C -44 -100 -80 -56 -80 0 C -80 56 -44 100 0 100 C 44 100 80 56 80 0 Z")
        wrapped = _wrap_scheme(cmds)
        assert wrapped.count("(") == wrapped.count(")")

    def test_contains_valid_keywords_only(self):
        cmds = parse_and_normalize("M 0 0 L 50 0 C 50 50 0 50 0 0 Z")
        wrapped = _wrap_scheme(cmds)
        allowed = {"moveto", "lineto", "curveto", "closepath"}
        keywords = re.findall(r"\((\w+)", wrapped)
        for kw in keywords:
            assert kw in allowed, f"Unexpected keyword: {kw}"

    def test_coordinates_in_semitone_range(self):
        """Wrapped coordinates should be /100 scaled (semitone units, not SVG units)."""
        cmds = parse_and_normalize("M 80 0 C 80 -100 -80 -100 -80 0 Z")
        wrapped = _wrap_scheme(cmds)
        numbers = [float(n) for n in re.findall(r"-?[\d.]+", wrapped)]
        for n in numbers:
            assert abs(n) < 10, f"Coordinate {n} looks unscaled"

    def test_y_is_inverted(self):
        """SVG Y-down → LilyPond Y-up: positive SVG Y should become negative in Scheme."""
        cmds = parse_and_normalize("M 0 100")  # SVG y=100 (downward)
        wrapped = _wrap_scheme(cmds)
        assert "(moveto 0.0 -1.0)" in wrapped


class TestLilypondDataEllipse:
    """Test data-lilypond-* format with a simple elliptical notehead shape."""

    ELLIPSE_D = (
        "M 80 0 C 80 -56 44 -100 0 -100 "
        "C -44 -100 -80 -56 -80 0 "
        "C -80 56 -44 100 0 100 "
        "C 44 100 80 56 80 0 Z"
    )

    def test_ellipse_wrapped_has_moveto(self):
        cmds = parse_and_normalize(self.ELLIPSE_D)
        wrapped = _wrap_scheme(cmds)
        assert "(moveto" in wrapped

    def test_ellipse_wrapped_has_closepath(self):
        cmds = parse_and_normalize(self.ELLIPSE_D)
        wrapped = _wrap_scheme(cmds)
        assert "(closepath)" in wrapped

    def test_ellipse_wrapped_has_curveto(self):
        cmds = parse_and_normalize(self.ELLIPSE_D)
        wrapped = _wrap_scheme(cmds)
        assert "(curveto" in wrapped

    def test_ellipse_round_trip_consistency(self):
        """Wrapped scheme from normalized path should match scheme from same path re-parsed."""
        cmds1 = parse_and_normalize(self.ELLIPSE_D)
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        wrapped1 = _wrap_scheme(cmds1)
        wrapped2 = _wrap_scheme(cmds2)
        assert wrapped1 == wrapped2

    def test_ellipse_scheme_matches_direct_export(self):
        """Wrapped format should contain the same content as format_scheme (just wrapped)."""
        cmds = parse_and_normalize(self.ELLIPSE_D)
        direct_scheme = format_scheme(cmds)
        wrapped = _wrap_scheme(cmds)
        # The wrapped version should contain the direct scheme content
        assert direct_scheme in wrapped
        # And the wrapper adds '( at start and ) is already the last char of closepath
        assert wrapped == f"'(\n{direct_scheme})"


class TestLilypondDataAngular:
    """Test with angular shapes (kite/diamond) — lineto-heavy paths."""

    KITE_D = "M 0 -100 L 80 0 L 0 100 L -80 0 Z"
    DIAMOND_D = "M 0 -100 L 70 0 L 0 100 L -70 0 Z"

    def test_kite_uses_lineto(self):
        cmds = parse_and_normalize(self.KITE_D)
        wrapped = _wrap_scheme(cmds)
        assert "(lineto" in wrapped
        # Should have no curveto (all straight lines)
        assert "(curveto" not in wrapped

    def test_kite_has_four_lineto(self):
        cmds = parse_and_normalize(self.KITE_D)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.count("(lineto") == 3  # L L L (first point is moveto)

    def test_diamond_coordinates_correct(self):
        """Verify specific coordinates for diamond: M 0 -100 → moveto 0.0 1.0 (Y inverted, /100)."""
        cmds = parse_and_normalize(self.DIAMOND_D)
        wrapped = _wrap_scheme(cmds)
        assert "(moveto 0.0 1.0)" in wrapped    # (0, -100) → (0.0, 1.0)
        assert "(lineto 0.7" in wrapped           # (70, 0) → (0.7, ...)
        assert "(lineto 0.0 -1.0)" in wrapped    # (0, 100) → (0.0, -1.0)
        assert "(lineto -0.7" in wrapped          # (-70, 0) → (-0.7, ...)

    def test_kite_round_trip(self):
        cmds1 = parse_and_normalize(self.KITE_D)
        svg_d = format_svg_d(cmds1, decimals=3)
        cmds2 = parse_and_normalize(svg_d)
        assert _wrap_scheme(cmds1) == _wrap_scheme(cmds2)


class TestLilypondDataCurves:
    """Test with shapes that have mixed curves and lines."""

    # A rounded-top kite: curve at top, straight sides
    ROUNDED_KITE_D = (
        "M 0 -100 C 44 -100 80 -56 80 0 "
        "L 0 100 L -80 0 "
        "C -80 -56 -44 -100 0 -100 Z"
    )

    def test_mixed_has_both_curveto_and_lineto(self):
        cmds = parse_and_normalize(self.ROUNDED_KITE_D)
        wrapped = _wrap_scheme(cmds)
        assert "(curveto" in wrapped
        assert "(lineto" in wrapped

    def test_mixed_balanced_parens(self):
        cmds = parse_and_normalize(self.ROUNDED_KITE_D)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.count("(") == wrapped.count(")")

    def test_curveto_has_six_numbers(self):
        cmds = parse_and_normalize(self.ROUNDED_KITE_D)
        wrapped = _wrap_scheme(cmds)
        for line in wrapped.split("\n"):
            if "(curveto" in line:
                numbers = re.findall(r"-?[\d.]+", line)
                assert len(numbers) == 6, f"curveto with wrong arg count: {line}"


class TestLilypondDataHollow:
    """Test data-lilypond-hollow attribute format (smaller path inside notehead)."""

    OUTER_D = "M 80 0 C 80 -56 44 -100 0 -100 C -44 -100 -80 -56 -80 0 C -80 56 -44 100 0 100 C 44 100 80 56 80 0 Z"
    INNER_D = "M 50 0 C 50 -36 28 -64 0 -64 C -28 -64 -50 -36 -50 0 C -50 36 -28 64 0 64 C 28 64 50 36 50 0 Z"

    def test_hollow_is_valid_wrapped_scheme(self):
        cmds = parse_and_normalize(self.INNER_D)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.startswith("'(")
        assert wrapped.count("(") == wrapped.count(")")

    def test_hollow_smaller_than_notehead(self):
        """Hollow path coordinates should be smaller than notehead (inner cutout)."""
        outer_cmds = parse_and_normalize(self.OUTER_D)
        inner_cmds = parse_and_normalize(self.INNER_D)
        outer_wrapped = _wrap_scheme(outer_cmds)
        inner_wrapped = _wrap_scheme(inner_cmds)
        # Extract max absolute coordinate from each
        outer_nums = [abs(float(n)) for n in re.findall(r"-?[\d.]+", outer_wrapped)]
        inner_nums = [abs(float(n)) for n in re.findall(r"-?[\d.]+", inner_wrapped)]
        assert max(inner_nums) < max(outer_nums)

    def test_notehead_and_hollow_independent(self):
        """Notehead and hollow produce different wrapped outputs."""
        outer = _wrap_scheme(parse_and_normalize(self.OUTER_D))
        inner = _wrap_scheme(parse_and_normalize(self.INNER_D))
        assert outer != inner


class TestLilypondDataGlyph:
    """Test data-lilypond-glyph format for general glyph mode paths."""

    GLYPH_D = "M 0 0 L 100 0 L 100 400 L 0 400 Z"

    def test_glyph_wrapped_valid(self):
        cmds = parse_and_normalize(self.GLYPH_D)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.startswith("'(")
        assert wrapped.count("(") == wrapped.count(")")

    def test_glyph_uses_same_format_as_notehead(self):
        """Glyph mode uses the same wrapping format as notehead mode."""
        cmds = parse_and_normalize(self.GLYPH_D)
        direct = format_scheme(cmds)
        wrapped = _wrap_scheme(cmds)
        assert wrapped == f"'(\n{direct})"


class TestLilypondDataFromDirtyPaths:
    """Verify that dirty SVG paths normalize correctly through to wrapped scheme."""

    def test_arc_path_normalizes_to_valid_scheme(self):
        """SVG arc → cubic Bézier → valid wrapped LilyPond Scheme."""
        d = "M 0 0 A 50 50 0 0 1 100 0 A 50 50 0 0 1 0 0 Z"
        cmds = parse_and_normalize(d)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.startswith("'(")
        assert wrapped.count("(") == wrapped.count(")")
        assert "(curveto" in wrapped
        assert "(closepath)" in wrapped

    def test_quadratic_path_normalizes(self):
        d = "M 0 0 Q 50 -100 100 0 T 200 0 Z"
        cmds = parse_and_normalize(d)
        wrapped = _wrap_scheme(cmds)
        assert "(curveto" in wrapped
        assert "(closepath)" in wrapped

    def test_relative_path_normalizes(self):
        d = "m 80 0 c 0 -56 -36 -100 -80 -100 c -44 0 -80 44 -80 100 c 0 56 36 100 80 100 c 44 0 80 -44 80 -100 z"
        cmds = parse_and_normalize(d)
        wrapped = _wrap_scheme(cmds)
        assert wrapped.startswith("'(")
        assert "(moveto" in wrapped
        assert "(closepath)" in wrapped
        # All coordinates should be in semitone range (÷100)
        numbers = [float(n) for n in re.findall(r"-?[\d.]+", wrapped)]
        for n in numbers:
            assert abs(n) < 10, f"Coordinate {n} looks unscaled"

# ═══════════════════════════════════════════════════════════════════════════════
#  _cubic_axis_extremes
# ═══════════════════════════════════════════════════════════════════════════════

class TestCubicAxisExtremes:
    """Test the cubic Bézier axis extreme-finding helper."""

    def test_straight_line_no_extremes(self):
        """A straight line (colinear control points) has no interior extremes."""
        result = _cubic_axis_extremes(0, 10, 20, 30)
        assert result == []

    def test_symmetric_bulge_has_one_extreme(self):
        """A symmetric outward bulge has one X extreme at t=0.5."""
        # P0=0, P1=100, P2=100, P3=0 — bulges out to ~75 at t=0.5
        result = _cubic_axis_extremes(0, 100, 100, 0)
        assert len(result) == 1
        t, val = result[0]
        assert t == pytest.approx(0.5, abs=1e-6)
        assert val == pytest.approx(75.0, abs=1e-6)

    def test_s_curve_has_two_extremes(self):
        """An S-curve (control points on opposite sides) has two extremes."""
        # P0=0, P1=100, P2=-100, P3=0 — crosses axis twice
        result = _cubic_axis_extremes(0, 100, -100, 0)
        assert len(result) == 2
        # One should be positive, one negative
        vals = sorted(v for _, v in result)
        assert vals[0] < 0
        assert vals[1] > 0

    def test_monotonic_no_extremes(self):
        """A monotonically increasing curve has no interior extremes."""
        result = _cubic_axis_extremes(0, 10, 90, 100)
        assert result == []

    def test_degenerate_zero_length(self):
        """All four control values equal — no extremes."""
        result = _cubic_axis_extremes(50, 50, 50, 50)
        assert result == []

    def test_extreme_at_boundary_excluded(self):
        """Extremes exactly at t=0 or t=1 are not included (only interior)."""
        # Linear: extreme is at endpoint, not interior
        result = _cubic_axis_extremes(100, 50, 25, 0)
        assert result == []


# ═══════════════════════════════════════════════════════════════════════════════
#  path_extreme_points
# ═══════════════════════════════════════════════════════════════════════════════

class TestPathExtremePoints:
    """Test full path extreme point calculation."""

    def test_diamond_all_vertices(self):
        """Diamond (all lineto) — extremes are exactly the four vertices."""
        d = "M 0 -100 L 80 0 L 0 100 L -80 0 Z"
        points = path_extreme_points(parse_and_normalize(d))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        assert max(xs) == pytest.approx(80)
        assert min(xs) == pytest.approx(-80)
        assert max(ys) == pytest.approx(100)
        assert min(ys) == pytest.approx(-100)

    def test_circle_extremes_beyond_control_points(self):
        """Circle approximation — curve extremes extend to full radius."""
        # Standard 4-segment circle approximation, radius 100
        K = 55.228  # (4/3)(sqrt(2) - 1) * 100
        d = (
            f"M 100 0 "
            f"C 100 {K} {K} 100 0 100 "
            f"C {-K} 100 -100 {K} -100 0 "
            f"C -100 {-K} {-K} -100 0 -100 "
            f"C {K} -100 100 {-K} 100 0 Z"
        )
        points = path_extreme_points(parse_and_normalize(d))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        assert max(xs) == pytest.approx(100, abs=0.5)
        assert min(xs) == pytest.approx(-100, abs=0.5)
        assert max(ys) == pytest.approx(100, abs=0.5)
        assert min(ys) == pytest.approx(-100, abs=0.5)

    def test_rounded_diamond_extremes_beyond_vertices(self):
        """Rounded diamond from real-world use — curves bulge past vertices.

        This is the exact path from the bug report: a diamond whose corners
        are rounded with cubic Beziers that extend to ~154 on each axis,
        well beyond the vertex endpoints at ~137.67.
        """
        d = (
            "M -29.675 137.67 "
            "L -137.67 29.676 "
            "C -154.11 13.236 -154.11 -13.235 -137.67 -29.675 "
            "L -29.675 -137.67 "
            "C -13.235 -154.11 13.235 -154.11 29.676 -137.67 "
            "L 137.67 -29.675 "
            "C 154.11 -13.235 154.11 13.236 137.67 29.676 "
            "L 29.676 137.67 "
            "C 13.236 154.11 -13.235 154.11 -29.675 137.67 Z"
        )
        points = path_extreme_points(parse_and_normalize(d))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        # The vertex endpoints are at +/-137.67, but curves bulge to ~150
        assert max(xs) > 137.67, "maxX should exceed the vertex endpoint"
        assert max(xs) == pytest.approx(150.0, abs=1.0)
        assert min(xs) < -137.67, "minX should exceed the vertex endpoint"
        assert min(xs) == pytest.approx(-150.0, abs=1.0)

    def test_rounded_diamond_stem_y_at_extreme_x(self):
        """At the rightmost extreme of the rounded diamond, Y should be near 0."""
        d = (
            "M -29.675 137.67 "
            "L -137.67 29.676 "
            "C -154.11 13.236 -154.11 -13.235 -137.67 -29.675 "
            "L -29.675 -137.67 "
            "C -13.235 -154.11 13.235 -154.11 29.676 -137.67 "
            "L 137.67 -29.675 "
            "C 154.11 -13.235 154.11 13.236 137.67 29.676 "
            "L 29.676 137.67 "
            "C 13.236 154.11 -13.235 154.11 -29.675 137.67 Z"
        )
        points = path_extreme_points(parse_and_normalize(d))
        # Find the point with the maximum X
        rightmost = max(points, key=lambda p: p[0])
        # At the rightmost curve apex, Y should be near zero (midpoint of the side)
        assert abs(rightmost[1]) < 1.0, f"Y at rightmost extreme should be ~0, got {rightmost[1]}"

    def test_ellipse_extremes(self):
        """Standard ellipse — extremes at the axis endpoints."""
        d = (
            "M 80 0 C 80 -56 44 -100 0 -100 "
            "C -44 -100 -80 -56 -80 0 "
            "C -80 56 -44 100 0 100 "
            "C 44 100 80 56 80 0 Z"
        )
        points = path_extreme_points(parse_and_normalize(d))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        assert max(xs) == pytest.approx(80, abs=0.5)
        assert min(xs) == pytest.approx(-80, abs=0.5)
        assert max(ys) == pytest.approx(100, abs=0.5)
        assert min(ys) == pytest.approx(-100, abs=0.5)

    def test_square_all_lineto(self):
        """Square — all extremes are at vertices, no curve extremes added."""
        d = "M -50 -50 L 50 -50 L 50 50 L -50 50 Z"
        cmds = parse_and_normalize(d)
        points = path_extreme_points(cmds)
        # Should have exactly 4 points (the 4 vertices from M + 3 L)
        assert len(points) == 4
        xs = [p[0] for p in points]
        assert max(xs) == pytest.approx(50)
        assert min(xs) == pytest.approx(-50)

    def test_empty_path(self):
        """Empty command list returns no points."""
        assert path_extreme_points([]) == []


# ═══════════════════════════════════════════════════════════════════════════════
#  Arc conversion — endpoint snapping and numerical accuracy
# ═══════════════════════════════════════════════════════════════════════════════

class TestArcEndpointSnapping:
    """The final cubic endpoint must exactly match the arc's target (x2, y2)."""

    def test_final_endpoint_exact(self):
        """arc_to_curves snaps last endpoint to (x2, y2) exactly."""
        curves = arc_to_curves(0, 0, 25, 25, 0, False, True, 50, 0)
        # Last endpoint must be EXACTLY 50, 0 — not approximately
        assert curves[-1][1][-2] == 50
        assert curves[-1][1][-1] == 0

    def test_full_circle_endpoint_exact(self):
        """After two semicircles, final endpoint must return exactly to start."""
        curves1 = arc_to_curves(0, 0, 25, 25, 0, False, True, 50, 0)
        end1_x, end1_y = curves1[-1][1][-2], curves1[-1][1][-1]
        curves2 = arc_to_curves(end1_x, end1_y, 25, 25, 0, False, True, 0, 0)
        assert curves2[-1][1][-2] == 0
        assert curves2[-1][1][-1] == 0

    def test_ellipse_endpoint_exact(self):
        """Elliptical arc snaps final endpoint exactly."""
        curves = arc_to_curves(0, 0, 50, 25, 0, False, True, 100, 0)
        assert curves[-1][1][-2] == 100
        assert curves[-1][1][-1] == 0

    def test_rotated_ellipse_endpoint_exact(self):
        """Rotated elliptical arc snaps final endpoint exactly."""
        curves = arc_to_curves(0, 0, 50, 25, 45, False, True, 100, 0)
        assert curves[-1][1][-2] == 100
        assert curves[-1][1][-1] == 0


class TestArcZeroExtent:
    """Zero angular extent arcs degrade to a line."""

    def test_zero_extent_from_near_coincident(self):
        """When radii force a degenerate arc, result should still be valid."""
        # Tiny radii that are too small for the distance — will be scaled up,
        # should still produce valid cubics with exact endpoint
        curves = arc_to_curves(0, 0, 1, 1, 0, False, True, 50, 0)
        assert len(curves) >= 1
        assert curves[-1][1][-2] == 50
        assert curves[-1][1][-1] == 0


class TestArcRadiiTolerance:
    """Radii on the boundary (lambda ≈ 1.0) are handled with tolerance."""

    def test_borderline_radii(self):
        """Radii that are exactly on the boundary should not crash."""
        # Distance between points = 50, so for a semicircle we need r >= 25.
        # Test with r = 25.0 (exactly at boundary — lambda = 1.0).
        curves = arc_to_curves(0, 0, 25, 25, 0, False, True, 50, 0)
        assert len(curves) >= 1
        assert curves[-1][1][-2] == 50
        assert curves[-1][1][-1] == 0


class TestArcVsInkscapeReference:
    """Compare arc_to_curves output against Inkscape 'To Absolute' reference.

    Reference data: an ellipse with rx=67.112, ry=44.742, defined by 4 arc
    commands (each spanning ~90°).  Inkscape converts to 8 cubics (2 per arc)
    using its own splitting strategy; our implementation may use fewer segments
    per arc (1 per ≤90° span) which is mathematically equivalent but produces
    different control point values.  Tests validate geometric properties rather
    than exact control-point-for-control-point matching.
    """

    ARC_PATH = (
        "M 127.1995315551758,111.9408645629883 "
        "A 67.11249542236328,44.74166488647461 0 0 1 60.0870361328125,156.6825294494629 "
        "A 67.11249542236328,44.74166488647461 0 0 1 -7.025459289550782,111.9408645629883 "
        "A 67.11249542236328,44.74166488647461 0 0 1 60.0870361328125,67.19919967651367 "
        "a 67.11249542236328,44.74166488647461 0 0 1 67.11249542236329,44.74166488647463 "
        "z"
    )

    # Ellipse parameters (derived from the arc commands)
    ECX, ECY = 60.087, 111.941
    ERX, ERY = 67.112, 44.742

    def _get_cubics(self):
        result = parse_and_normalize(self.ARC_PATH)
        return [r for r in result if r[0] == "C"]

    def test_segment_count_at_least_four(self):
        """4 quarter-ellipse arcs should produce at least 4 cubic segments."""
        cubics = self._get_cubics()
        assert len(cubics) >= 4

    def test_all_endpoints_on_ellipse(self):
        """Every cubic endpoint lies on the expected ellipse."""
        cubics = self._get_cubics()
        for i, c in enumerate(cubics):
            ex, ey = c[1][-2], c[1][-1]
            val = ((ex - self.ECX) / self.ERX) ** 2 + ((ey - self.ECY) / self.ERY) ** 2
            assert val == pytest.approx(1.0, abs=0.02), (
                f"Cubic {i} endpoint ({ex:.3f}, {ey:.3f}) not on ellipse: "
                f"equation value = {val:.4f}"
            )

    def test_arc_transition_endpoints_match(self):
        """The endpoint of each arc matches the expected quadrant points."""
        result = parse_and_normalize(self.ARC_PATH)
        cubics = [r for r in result if r[0] == "C"]

        # Expected quadrant endpoints (cardinal points of the ellipse):
        expected_endpoints = [
            (60.087, 156.683),   # bottom (cx, cy+ry)
            (-7.025, 111.941),   # left   (cx-rx, cy)
            (60.087, 67.199),    # top    (cx, cy-ry)
            (127.200, 111.941),  # right  (cx+rx, cy) — return to start
        ]

        # Each arc's last cubic should end at the corresponding quadrant point.
        # Since each arc may produce 1 or 2 cubics, we check which cubics land
        # near each expected endpoint.
        cubic_endpoints = [(c[1][-2], c[1][-1]) for c in cubics]
        for ex, ey in expected_endpoints:
            found = any(
                abs(cx - ex) < 0.1 and abs(cy - ey) < 0.1
                for cx, cy in cubic_endpoints
            )
            assert found, (
                f"No cubic endpoint near expected quadrant point ({ex}, {ey}). "
                f"Got endpoints: {cubic_endpoints}"
            )

    def test_closure_exact(self):
        """Final cubic endpoint matches the M starting point exactly."""
        result = parse_and_normalize(self.ARC_PATH)
        cubics = [r for r in result if r[0] == "C"]
        final_x = cubics[-1][1][-2]
        final_y = cubics[-1][1][-1]
        assert final_x == pytest.approx(127.1995315551758, abs=0.01)
        assert final_y == pytest.approx(111.9408645629883, abs=0.01)

    def test_bounding_box_matches_ellipse(self):
        """The collective bounding box of the cubics matches the ellipse extents."""
        cubics = self._get_cubics()
        all_x = []
        all_y = []
        for c in cubics:
            args = c[1]
            for j in range(0, 6, 2):
                all_x.append(args[j])
                all_y.append(args[j + 1])
        # Control points should be near the ellipse, bounding box should
        # roughly match: cx ± rx, cy ± ry
        assert min(all_x) < self.ECX - self.ERX + 5
        assert max(all_x) > self.ECX + self.ERX - 5
        assert min(all_y) < self.ECY - self.ERY + 5
        assert max(all_y) > self.ECY + self.ERY - 5


class TestArcToBeziers:
    """Direct tests of the _arc_to_beziers unit-circle helper."""

    def test_quarter_circle_kappa_value(self):
        """The kappa coefficient for a quarter-circle must be ≈0.5522847498."""
        # This is THE critical value — 4/3 * (√2 - 1)
        import math as m
        expected_kappa = (4.0 / 3.0) * (m.sqrt(2) - 1)
        pts = _arc_to_beziers(0, m.pi / 2)
        # CP1 = (1, kappa) for a quarter-arc starting at angle 0
        actual_kappa = pts[1]  # cp1y
        assert actual_kappa == pytest.approx(expected_kappa, rel=1e-10), (
            f"kappa={actual_kappa}, expected={expected_kappa}"
        )

    def test_quarter_circle_single_segment(self):
        """Quarter circle (π/2) produces 6 values (1 segment)."""
        pts = _arc_to_beziers(0, math.pi / 2)
        assert len(pts) == 6

    def test_semicircle_two_segments(self):
        """Semicircle (π) produces 12 values (2 segments)."""
        pts = _arc_to_beziers(0, math.pi)
        assert len(pts) == 12

    def test_full_circle_four_segments(self):
        """Full circle (2π) produces 24 values (4 segments)."""
        pts = _arc_to_beziers(0, 2 * math.pi)
        assert len(pts) == 24

    def test_endpoint_on_unit_circle(self):
        """Each segment endpoint should lie on the unit circle."""
        pts = _arc_to_beziers(0, math.pi)
        for i in range(0, len(pts), 6):
            ex, ey = pts[i + 4], pts[i + 5]
            r = math.sqrt(ex * ex + ey * ey)
            assert r == pytest.approx(1.0, abs=1e-10)

    def test_semicircle_cubics_match_inkscape(self):
        """A semicircular arc's 2 cubics should match the Inkscape reference.

        Inkscape splits this ellipse's arcs 3 & 4 into 2 cubics each,
        and those match our output exactly when we also produce 2 segments.
        Test a simple r=25 semicircle against known-good values.
        """
        # Semicircle: from (50, 0) to (0, 0) with r=25, center at (25, 0)
        # On unit circle: kappa ≈ 0.5523 for each quarter
        pts = _arc_to_beziers(0, math.pi)
        # First segment ends at (0, 1), second at (-1, 0)
        assert pts[4] == pytest.approx(0, abs=1e-10)
        assert pts[5] == pytest.approx(1, abs=1e-10)
        assert pts[10] == pytest.approx(-1, abs=1e-10)
        assert pts[11] == pytest.approx(0, abs=1e-10)


class TestParseSemitones:
    """parse_semitones: string → float with range validation."""

    def test_valid_value(self):
        assert parse_semitones("2.72", "Notehead Height", 0.5, 20.0) == pytest.approx(2.72)

    def test_non_numeric_value_raises(self):
        # AbortExtension is mocked as Exception
        with pytest.raises(Exception, match=r"Notehead Height: 'abc' is not a valid number"):
            parse_semitones("abc", "Notehead Height", 0.5, 20.0)

    def test_out_of_range_value_raises(self):
        with pytest.raises(Exception, match=r"Target Height: 60\.0 is out of range\. "
                                            r"Please enter a value between 0\.5 and 50\.0"):
            parse_semitones("60", "Target Height", 0.5, 50.0)


class TestStemAttachmentPoint:
    """stem_attachment_point: where a stem rect meets the notehead (SVG units)."""

    def test_up_is_bottom_centre(self):
        assert stem_attachment_point(80.0, -340.0, 20.0, 350.0, up=True) == (90.0, 10.0)

    def test_down_is_top_centre(self):
        assert stem_attachment_point(-100.0, 15.0, 20.0, 350.0, up=False) == (-90.0, 15.0)


class TestStemDefine:
    """stem_define: SVG point → LilyPond define, /100 with Y inverted."""

    def test_scaling_and_y_inversion(self):
        assert stem_define("nh-notehead-stem-minim-up", (90.0, 10.0)) == \
            "#(define nh-notehead-stem-minim-up '(0.9 . -0.1))"

    def test_negative_svg_y_becomes_positive(self):
        assert stem_define("nh-notehead-stem-minim-down", (-90.0, -15.0)) == \
            "#(define nh-notehead-stem-minim-down '(-0.9 . 0.15))"

    def test_rounds_to_four_places(self):
        assert stem_define("s", (12.345678, -98.76543)) == "#(define s '(0.1235 . 0.9877))"


ELLIPSE_D = ('M 120 0 C 120 -55 66 -100 0 -100 C -66 -100 -120 -55 -120 0 '
             'C -120 55 -66 100 0 100 C 66 100 120 55 120 0 Z')
# The operator's KiteUp and Heart-Left, as formatted (D:\notehead-configs)
KITE_D = 'M -0.0 200.0 L -200.0 99.985 L -0.0 -200.0 L 200.0 99.985 Z'
HEART_D = ('M -0.0 -103.091 C 14.793 -244.785 225.439 -227.263 225.439 -71.574 '
           'C 225.439 56.501 71.608 134.938 -0.0 200.0 '
           'C -67.887 137.609 -225.439 56.501 -225.439 -71.574 '
           'C -225.439 -229.668 -16.117 -243.708 -0.0 -103.091 Z')


class TestCentreLineCrossings:
    """centre_line_crossings: the highest and lowest crossing of a vertical."""

    def test_curve(self):
        assert centre_line_crossings(parse_and_normalize(ELLIPSE_D)) == pytest.approx((-100.0, 100.0))

    def test_curve_off_centre(self):
        # x = 60 on the ellipse's cubics, against the cubic solved by bisection here
        top, bottom = centre_line_crossings(parse_and_normalize(ELLIPSE_D), 60.0)
        assert -100.0 < top < -50.0 and bottom == pytest.approx(-top, abs=1e-9)

    def test_straight_edge(self):
        commands = parse_and_normalize(KITE_D)
        assert centre_line_crossings(commands) == pytest.approx((-200.0, 200.0))
        # x = 50 meets the upper right edge and the closing edge
        assert centre_line_crossings(commands, 50.0) == pytest.approx(
            (-200.0 + 299.985 / 4, 200.0 - 100.015 / 4))

    def test_heart_cleft(self):
        # The highest crossing is the cleft between the lobes, not a lobe
        top, bottom = centre_line_crossings(parse_and_normalize(HEART_D))
        assert (top, bottom) == pytest.approx((-103.091, 200.0))

    def test_line_that_misses(self):
        assert centre_line_crossings(parse_and_normalize(ELLIPSE_D), 500.0) is None


class TestMiddleStemEnds:
    """middle_stem_ends: rule B, across the stem's width (design note)."""

    def test_kite_corners_on_the_edges(self):
        # The operator's hand-placed KiteUp middles, 44.444 wide
        up, down = middle_stem_ends(parse_and_normalize(KITE_D), 44.44444444444444 / 2)
        assert (up, down) == pytest.approx((-166.6683, 188.8872), abs=1e-3)

    def test_heart(self):
        up, down = middle_stem_ends(parse_and_normalize(HEART_D), 44.44444444444444 / 2)
        assert up == pytest.approx(-103.091)
        assert down == pytest.approx(181.16, abs=0.01)

    def test_flat_ellipse_top(self):
        up, down = middle_stem_ends(parse_and_normalize(ELLIPSE_D), 10.0)
        assert -100.0 < up < -99.0 and down == pytest.approx(-up)

    def test_outline_off_the_centre_line(self):
        # A notehead drawn wholly right of x = 0 has no crossing in the width
        assert middle_stem_ends(parse_and_normalize('M 100 0 L 200 0 L 150 50 Z'), 10.0) is None


class TestStemPlaceFromPosition:
    """stem_place_from_position: side when nearer the edge than the centre line."""

    LEFT, RIGHT = -120.0, 120.0

    @pytest.mark.parametrize('cx,place', [
        (0.0, 'middle'), (59.0, 'middle'), (60.0, 'middle'), (61.0, 'side'), (110.0, 'side'),
        (-59.0, 'middle'), (-60.0, 'middle'), (-61.0, 'side'), (-110.0, 'side'),
    ])
    def test_boundary(self, cx, place):
        rect = (cx - 10.0, -350.0, 20.0, 350.0)
        assert stem_place_from_position(rect, self.LEFT, self.RIGHT) == place


class TestMinimStemPair:
    """minim_stem_pair: the minim placemarkers are both present or both absent."""

    def test_both_present(self):
        rects = {'stem-minim-up': (80.0, -340.0, 20.0, 350.0),
                 'stem-minim-down': (-100.0, 15.0, 20.0, 350.0)}
        assert minim_stem_pair(rects) == rects

    def test_both_absent(self):
        assert minim_stem_pair({}) == {}

    def test_missing_down_raises_naming_it(self):
        with pytest.raises(Exception, match=r"Missing minim stem placemarker: stem-minim-down\."):
            minim_stem_pair({'stem-minim-up': (80.0, -340.0, 20.0, 350.0)})

    def test_missing_up_raises_naming_it(self):
        with pytest.raises(Exception, match=r"Missing minim stem placemarker: stem-minim-up\."):
            minim_stem_pair({'stem-minim-down': (-100.0, 15.0, 20.0, 350.0)})


# ── The extension itself, run on the SVG fixtures ────────────────────────────

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tests')

# The toolkit before 1.2.0: one unnamed pair, stem-up and stem-down
UNNAMED = '--stem_places=unnamed'


def run_toolkit(svg_path, *options):
    """Run MusicGlyphToolkit on svg_path with the given options; return the output root.

    inkex writes nothing when the effect leaves the document unchanged, and
    Inkscape then keeps the document as it was; so does this helper.
    """
    out = io.BytesIO()
    MusicGlyphToolkit().run([*options, str(svg_path)], output=out)
    result = out.getvalue() or pathlib.Path(svg_path).read_bytes()
    return inkex.load_svg(io.BytesIO(result)).getroot()


def rerun_toolkit(doc, tmp_path, *options):
    """Save doc, as Inkscape would after hand edits, and run the extension on it again."""
    path = tmp_path / 'rerun.svg'
    path.write_bytes(doc.tostring())
    return run_toolkit(path, *options)


def in_guidelines_layer(doc, eid):
    return any(a.get('id') == GUIDELINES_LAYER_ID
               for a in doc.getElementById(eid).iterancestors())


class TestUpdateKeepsDrawingOutOfGuidelinesLayer:
    """H1: Update never clears or recreates the drawing in the guidelines layer."""

    DRAWING = ('notehead', 'stem-up', 'stem-down')

    def test_current_layer_is_guidelines_layer(self, tmp_path):
        doc = run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED)
        doc.namedview.set('inkscape:current-layer', GUIDELINES_LAYER_ID)
        doc = rerun_toolkit(doc, tmp_path, UNNAMED)
        for eid in self.DRAWING:
            assert doc.getElementById(eid) is not None, eid
            assert not in_guidelines_layer(doc, eid), eid

    def test_notehead_inside_guidelines_layer_is_moved_out(self, tmp_path):
        doc = run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED)
        doc.getElementById(GUIDELINES_LAYER_ID).append(doc.getElementById('notehead'))
        doc = rerun_toolkit(doc, tmp_path, UNNAMED)
        for eid in self.DRAWING:
            assert doc.getElementById(eid) is not None, eid
            assert not in_guidelines_layer(doc, eid), eid
        # No layer outside the guidelines layer holds it, so it lands at the root
        assert doc.getElementById('notehead').getparent() is doc

    def test_user_shapes_in_guidelines_layer_survive(self, tmp_path):
        doc = run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED)
        layer = doc.getElementById(GUIDELINES_LAYER_ID)
        inkex.etree.SubElement(layer, inkex.addNS('path', 'svg'),
                               {'id': 'user-shape', 'd': 'M 0 0 L 10 0 L 10 10 Z'})
        for sid, x, y in (('stem-minim-up', 50, -380), ('stem-minim-down', -70, 30)):
            inkex.etree.SubElement(layer, inkex.addNS('rect', 'svg'),
                                   {'id': sid, 'x': str(x), 'y': str(y),
                                    'width': '20', 'height': '350'})
        doc = rerun_toolkit(doc, tmp_path, UNNAMED)
        for eid in ('user-shape', 'stem-minim-up', 'stem-minim-down') + self.DRAWING:
            assert doc.getElementById(eid) is not None, eid
        ids = [e.get('id') for e in doc.iter()]
        assert ids.count(GUIDELINES_LAYER_ID) == 1
        assert ids.count('guideline-semi-i') == 1


class TestModeSwitchLeavesNothingStale:
    """M7: switching modes removes the other mode's data-* attributes and stem rects."""

    FIXTURE = os.path.join(FIXTURES, 'notehead_hollow.svg')
    STEMS = ('stem-up', 'stem-down', 'stem-minim-up', 'stem-minim-down')

    def test_notehead_then_glyph(self, tmp_path):
        doc = run_toolkit(self.FIXTURE, '--active_tab=tab_notehead')
        for sid, x, y in (('stem-minim-up', 50, -380), ('stem-minim-down', -70, 30)):
            inkex.etree.SubElement(doc.getElementById('layer1'), inkex.addNS('rect', 'svg'),
                                   {'id': sid, 'x': str(x), 'y': str(y),
                                    'width': '20', 'height': '350'})
        assert doc.getElementById('notehead').get('data-lilypond-notehead')
        assert doc.getElementById('hollow').get('data-lilypond-hollow')
        doc = rerun_toolkit(doc, tmp_path, '--active_tab=tab_glyph')
        for elem in doc.iter():
            assert elem.get('data-lilypond-notehead') is None, elem.get('id')
            assert elem.get('data-lilypond-hollow') is None, elem.get('id')
        for sid in self.STEMS:
            assert doc.getElementById(sid) is None, sid
        assert doc.getElementById('notehead').get('data-lilypond-glyph')

    def test_glyph_then_notehead(self, tmp_path):
        doc = run_toolkit(self.FIXTURE, '--active_tab=tab_glyph')
        assert doc.getElementById('hollow').get('data-semitone-height')
        doc = rerun_toolkit(doc, tmp_path, '--active_tab=tab_notehead')
        for elem in doc.iter():
            assert elem.get('data-lilypond-glyph') is None, elem.get('id')
        assert doc.getElementById('hollow').get('data-semitone-height') is None
        assert doc.getElementById('notehead').get('data-semitone-height') == '2.0'
        assert doc.getElementById('notehead').get('data-lilypond-notehead')


def rect_of(doc, sid):
    # Walk the tree: getElementById does not see rects added since the parse
    elem = next(e for e in doc.iter() if e.get('id') == sid)
    return tuple(float(elem.get(a)) for a in ('x', 'y', 'width', 'height'))


class TestRerunKeepsStemsWhereTheUserPutThem:
    """M2, M3: a re-run keeps stem and minim rects relative to the notehead."""

    FIXTURE = os.path.join(FIXTURES, 'notehead_basic.svg')
    STEMS = ('stem-up', 'stem-down', 'stem-minim-up', 'stem-minim-down')

    def first_run_with_hand_edits(self):
        """Process the fixture, then hand-move stem-up and draw the minim pair."""
        doc = run_toolkit(self.FIXTURE, UNNAMED)
        doc.getElementById('stem-up').set('x', '40')
        doc.getElementById('stem-up').set('y', '-380')
        for sid, x, y in (('stem-minim-up', 50, -380), ('stem-minim-down', -70, 30)):
            inkex.etree.SubElement(doc.getElementById('layer1'), inkex.addNS('rect', 'svg'),
                                   {'id': sid, 'x': str(x), 'y': str(y),
                                    'width': '20', 'height': '350'})
        return doc

    def test_same_height_keeps_moved_stem(self, tmp_path):
        doc = rerun_toolkit(self.first_run_with_hand_edits(), tmp_path, UNNAMED)
        assert rect_of(doc, 'stem-up')[:2] == (40.0, -380.0)
        assert rect_of(doc, 'stem-minim-up')[:2] == (50.0, -380.0)

    def test_new_height_moves_and_scales_all_four(self, tmp_path):
        doc = self.first_run_with_hand_edits()
        before = {sid: rect_of(doc, sid) for sid in self.STEMS}
        doc = rerun_toolkit(doc, tmp_path, '--nh_semitones=3', UNNAMED)
        bbox = doc.getElementById('notehead').bounding_box()
        assert bbox.height == pytest.approx(300.0, abs=0.01)
        cx, cy = bbox.center.x, bbox.center.y
        for sid in self.STEMS:
            expected = tuple(v * 1.5 for v in before[sid])
            assert rect_of(doc, sid) == pytest.approx(expected, abs=0.01), sid
        assert (cx, cy) == pytest.approx((0.0, 0.0), abs=0.01)

    def test_deleted_stem_down_is_regenerated(self, tmp_path):
        generated = rect_of(run_toolkit(self.FIXTURE, UNNAMED), 'stem-down')
        doc = self.first_run_with_hand_edits()
        stem_down = doc.getElementById('stem-down')
        stem_down.getparent().remove(stem_down)
        doc = rerun_toolkit(doc, tmp_path, UNNAMED)
        assert rect_of(doc, 'stem-down') == pytest.approx(generated)
        assert rect_of(doc, 'stem-up')[:2] == (40.0, -380.0)

    def test_unchecked_placemarkers_remove_both_stems(self, tmp_path):
        doc = rerun_toolkit(run_toolkit(self.FIXTURE, UNNAMED), tmp_path, '--stem_placemarkers=false', UNNAMED)
        assert doc.getElementById('stem-up') is None
        assert doc.getElementById('stem-down') is None


def update_bytes(svg_bytes, tmp_path, *options):
    """Save svg_bytes, run Update on it, and return the document it saves."""
    path = tmp_path / 'update.svg'
    path.write_bytes(svg_bytes)
    out = io.BytesIO()
    MusicGlyphToolkit().run([*options, str(path)], output=out)
    return out.getvalue() or svg_bytes


# Every choice of Stems to place on the stemless noteheads; on the files
# with an unnamed pair, every choice of what that pair is as well. The
# operator's copies run at their own height. notehead_minim takes only
# the unnamed pair: with any named place its minim pair stops the run.
_PLACES = ('both', 'side', 'middle', 'unnamed')
_STEMLESS = ('notehead_basic', 'notehead_hollow', 'notehead_arcs', 'diamond_unformatted')
_WITH_UNNAMED = (('diamond_formatted', '2.0'), ('oval_split_hollow_stem_middle', '3.19'),
                 ('heart_left_stem_middle', '4.0'))
STEM_CHOICES = ([(f, '2.0', p, 'ask') for f in _STEMLESS for p in _PLACES]
                + [(f, s, 'unnamed', 'ask') for f, s in _WITH_UNNAMED]
                + [(f, s, p, pair) for f, s in _WITH_UNNAMED
                   for p in _PLACES[:3] for pair in ('side', 'middle')])


class TestUpdateIsIdempotent:
    """Update on an updated document changes nothing, byte for byte: the
    first run measures the rounded paths that a second run would."""

    NOTEHEAD = ('notehead_basic', 'notehead_hollow', 'notehead_arcs', 'notehead_minim')
    GLYPH = ('glyph_mixed_commands', 'glyph_multipath')
    CASES = ([(f, 'tab_notehead') for f in NOTEHEAD] + [(f, 'tab_glyph') for f in GLYPH])

    @pytest.mark.parametrize('guidelines', ('true', 'false'))
    @pytest.mark.parametrize('fixture,tab', CASES)
    def test_second_update_changes_nothing(self, fixture, tab, guidelines, tmp_path):
        options = (f'--active_tab={tab}', f'--show_guidelines={guidelines}')
        source = pathlib.Path(FIXTURES, f'{fixture}.svg').read_bytes()
        first = update_bytes(source, tmp_path, *options, UNNAMED)
        assert update_bytes(first, tmp_path, *options, UNNAMED) == first

    def test_update_after_moving_a_stem_by_hand_keeps_it(self, tmp_path):
        source = pathlib.Path(FIXTURES, 'notehead_minim.svg').read_bytes()
        doc = inkex.load_svg(io.BytesIO(update_bytes(source, tmp_path, UNNAMED))).getroot()
        doc.getElementById('stem-up').set('x', '40')
        doc.getElementById('stem-up').set('y', '-380')
        moved = update_bytes(doc.tostring(), tmp_path, UNNAMED)
        assert update_bytes(moved, tmp_path, UNNAMED) == moved
        assert rect_of(inkex.load_svg(io.BytesIO(moved)).getroot(), 'stem-up')[:2] == (40.0, -380.0)

    @pytest.mark.parametrize('fixture,semitones,places,pair', STEM_CHOICES)
    def test_every_stem_choice(self, fixture, semitones, places, pair, tmp_path):
        options = (f'--nh_semitones={semitones}', f'--stem_places={places}', f'--unnamed_pair={pair}')
        source = pathlib.Path(FIXTURES, f'{fixture}.svg').read_bytes()
        first = update_bytes(source, tmp_path, *options)
        assert update_bytes(first, tmp_path, *options) == first

    @pytest.mark.parametrize('sid', NAMED_STEM_IDS)
    def test_every_named_stem_dragged_by_hand(self, sid, tmp_path):
        source = pathlib.Path(FIXTURES, 'notehead_basic.svg').read_bytes()
        doc = inkex.load_svg(io.BytesIO(update_bytes(source, tmp_path))).getroot()
        elem = next(e for e in doc.iter() if e.get('id') == sid)
        elem.set('x', '-60')
        elem.set('y', str(float(elem.get('y')) - 15))
        moved = update_bytes(doc.tostring(), tmp_path)
        assert update_bytes(moved, tmp_path) == moved
        assert rect_of(inkex.load_svg(io.BytesIO(moved)).getroot(), sid)[0] == -60.0


def write_svg(tmp_path, layer_attrs, body):
    """Write a one-layer document holding body; return its path."""
    path = tmp_path / 'input.svg'
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"'
        ' xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"'
        ' xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"'
        ' width="200" height="200" viewBox="0 0 200 200" sodipodi:docname="input.svg">'
        f'<g id="layer1" inkscape:groupmode="layer" {layer_attrs}>{body}</g></svg>',
        encoding='utf-8')
    return path


def transformed(doc):
    """Ids of the elements that still carry a transform."""
    return [e.get('id') for e in doc.iter() if e.get('transform') is not None]


def add_minim_pair_with_flipped_down(doc):
    """Draw stem-minim-up, and stem-minim-down at x -70..-50 stored as
    Inkscape stores a flip: x negated, transform scale(-1,1)."""
    layer = doc.getElementById('layer1')
    inkex.etree.SubElement(layer, inkex.addNS('rect', 'svg'),
                           {'id': 'stem-minim-up', 'x': '50', 'y': '-380',
                            'width': '20', 'height': '350'})
    inkex.etree.SubElement(layer, inkex.addNS('rect', 'svg'),
                           {'id': 'stem-minim-down', 'x': '50', 'y': '30',
                            'width': '20', 'height': '350',
                            'transform': 'scale(-1,1)'})
    return doc


class TestBakeTransforms:
    """H2, M8: groups', layers' and rects' transforms are baked in, none survive."""

    ELLIPSE = ('<path id="notehead" d="M 130 100 C 130 78 116 60 100 60 C 84 60 70 78 '
               '70 100 C 70 122 84 140 100 140 C 116 140 130 122 130 100 Z"/>')

    def test_rotated_group(self, tmp_path):
        # 60 wide, 80 tall; turned a quarter it is 80 wide, 60 tall
        svg = write_svg(tmp_path, '', f'<g id="g1" transform="rotate(90,100,100)">{self.ELLIPSE}</g>')
        doc = run_toolkit(svg, UNNAMED)
        bbox = doc.getElementById('notehead').bounding_box()
        assert bbox.height == pytest.approx(200.0, abs=0.01)
        assert bbox.width == pytest.approx(200.0 * 80 / 60, abs=0.01)
        assert transformed(doc) == []

    def test_flipped_group(self, tmp_path):
        # A triangle pointing right, flipped to point left
        svg = write_svg(tmp_path, '', '<g id="g1" transform="scale(-1,1)">'
                        '<path id="notehead" d="M 0 0 L 100 50 L 0 100 Z"/></g>')
        doc = run_toolkit(svg, UNNAMED)
        commands = parse_and_normalize(doc.getElementById('notehead').get('d'))
        assert [c for c, _ in commands] == ['M', 'L', 'L', 'Z']
        coords = [v for _, args in commands for v in args]
        assert coords == pytest.approx([100, -100, -100, 0, 100, 100], abs=1e-3)
        assert transformed(doc) == []

    def test_translated_legacy_layer(self, tmp_path):
        svg = write_svg(tmp_path, 'transform="translate(0,-552.36218)"', self.ELLIPSE)
        doc = run_toolkit(svg, UNNAMED)
        assert transformed(doc) == []
        bbox = doc.getElementById('notehead').bounding_box(True)
        assert (bbox.center.x, bbox.center.y) == pytest.approx((0.0, 0.0), abs=0.01)

    def test_flipped_stem_rect(self, tmp_path):
        doc = run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED)
        doc = rerun_toolkit(add_minim_pair_with_flipped_down(doc), tmp_path, UNNAMED)
        assert rect_of(doc, 'stem-minim-down') == pytest.approx((-70.0, 30.0, 20.0, 350.0))
        assert transformed(doc) == []

    def test_export_reads_flipped_stem_rect_where_it_is_drawn(self, tmp_path, monkeypatch):
        doc = add_minim_pair_with_flipped_down(run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED))
        svg = tmp_path / 'flipped.svg'
        svg.write_bytes(doc.tostring())
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.setenv('USERPROFILE', str(tmp_path))
        MusicGlyphToolkit().run(['--export_lilypond=true', UNNAMED, str(svg)], output=io.BytesIO())
        ly = (tmp_path / 'notehead-basic.ly').read_text(encoding='utf-8')
        # Top-centre of the rect as drawn, x -70..-50: (-60, 30) -> (-0.6 . -0.3)
        assert "#(define notehead-basic-notehead-stem-minim-down '(-0.6 . -0.3))" in ly


class TestPathStemAborts:
    """L4: a stem placemarker drawn as a <path> stops Update and export."""

    @pytest.mark.parametrize('sid', ['stem-up', 'stem-minim-down'])
    def test_update(self, sid, tmp_path, capsys):
        doc = run_toolkit(os.path.join(FIXTURES, 'notehead_basic.svg'), UNNAMED)
        layer = doc.getElementById('layer1')
        if sid == 'stem-up':
            layer.remove(doc.getElementById('stem-up'))
        else:
            inkex.etree.SubElement(layer, inkex.addNS('rect', 'svg'),
                                   {'id': 'stem-minim-up', 'x': '50', 'y': '-380',
                                    'width': '20', 'height': '350'})
        inkex.etree.SubElement(layer, inkex.addNS('path', 'svg'),
                               {'id': sid, 'd': 'M 50 -30 L 70 -30 L 70 -380 L 50 -380 Z'})
        with pytest.raises(SystemExit):
            rerun_toolkit(doc, tmp_path, UNNAMED)
        err = capsys.readouterr().err
        assert f"'{sid}' is a <path>, not a rectangle" in err
        assert 'draw it as a rectangle' in err

    def test_export(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv('HOME', str(tmp_path))
        monkeypatch.setenv('USERPROFILE', str(tmp_path))
        with pytest.raises(SystemExit):
            MusicGlyphToolkit().run(['--export_lilypond=true', UNNAMED,
                                     os.path.join(FIXTURES, 'notehead_for_export.svg')],
                                    output=io.BytesIO())
        assert "'stem-up' is a <path>, not a rectangle" in capsys.readouterr().err
        assert list(tmp_path.glob('*.ly')) == []


def add_named_stems(doc, parent=None):
    """Draw the four named stems on a formatted notehead_basic: the side
    pair at the edges, the middle pair on the centre line."""
    parent = doc.getElementById('layer1') if parent is None else parent
    for sid, x, y in (('stem-up-side', 100, -350), ('stem-down-side', -120, 0),
                      ('stem-up-middle', -10, -440), ('stem-down-middle', -10, 90)):
        inkex.etree.SubElement(parent, inkex.addNS('rect', 'svg'),
                               {'id': sid, 'x': str(x), 'y': str(y),
                                'width': '20', 'height': '350'})
    return doc


class TestNamedStemsAreStems:
    """The four named stems are read wherever stem-up and stem-down are."""

    FIXTURE = os.path.join(FIXTURES, 'notehead_basic.svg')

    def formatted_with_named(self, parent_id=None):
        doc = run_toolkit(self.FIXTURE, '--stem_placemarkers=false')
        parent = doc.getElementById(parent_id) if parent_id else None
        return add_named_stems(doc, parent)

    def test_transformed_named_rect_is_baked(self, tmp_path):
        doc = self.formatted_with_named()
        flipped = next(e for e in doc.iter() if e.get('id') == 'stem-down-middle')
        flipped.set('x', '-10')
        flipped.set('transform', 'scale(-1,1)')
        doc = rerun_toolkit(doc, tmp_path)
        assert rect_of(doc, 'stem-down-middle') == pytest.approx((-10.0, 90.0, 20.0, 350.0))
        assert transformed(doc) == []

    def test_named_rects_move_with_the_notehead(self, tmp_path):
        doc = self.formatted_with_named()
        before = {sid: rect_of(doc, sid) for sid in NAMED_STEM_IDS}
        doc = rerun_toolkit(doc, tmp_path, '--nh_semitones=3')
        for sid in NAMED_STEM_IDS:
            expected = tuple(v * 1.5 for v in before[sid])
            assert rect_of(doc, sid) == pytest.approx(expected, abs=0.01), sid

    @pytest.mark.parametrize('sid', NAMED_STEM_IDS)
    def test_named_path_stem_is_refused(self, sid, tmp_path, capsys):
        doc = run_toolkit(self.FIXTURE, '--stem_placemarkers=false')
        inkex.etree.SubElement(doc.getElementById('layer1'), inkex.addNS('path', 'svg'),
                               {'id': sid, 'd': 'M -10 -30 L 10 -30 L 10 -380 L -10 -380 Z'})
        with pytest.raises(SystemExit):
            rerun_toolkit(doc, tmp_path)
        assert f"'{sid}' is a <path>, not a rectangle" in capsys.readouterr().err

    def test_named_rects_count_in_the_bounds(self, tmp_path):
        doc = rerun_toolkit(self.formatted_with_named(), tmp_path)
        # stem-up-middle reaches y -440, stem-down-middle y 440
        view = next(e for e in doc.iter() if e.get('id') == FULL_VIEW_ID)
        top, height = (float(v) for v in view.get('viewBox').split()[1::2])
        assert (top, top + height) == pytest.approx((-440.0, 440.0))
        ids = {e.get('id') for e in doc.iter()}
        assert {'guideline-semi-iplus5', 'guideline-semi-iminus5'} <= ids

    def test_named_rects_are_gathered_behind_the_notehead(self, tmp_path):
        doc = rerun_toolkit(self.formatted_with_named(GUIDELINES_LAYER_ID), tmp_path)
        layer = doc.getElementById('layer1')
        order = [e.get('id') for e in layer]
        for sid in NAMED_STEM_IDS:
            assert sid in order, sid
            assert order.index(sid) < order.index('notehead'), sid
        assert not any(in_guidelines_layer(doc, sid) for sid in NAMED_STEM_IDS)

    def test_glyph_mode_removes_named_rects(self, tmp_path):
        doc = rerun_toolkit(self.formatted_with_named(), tmp_path, '--active_tab=tab_glyph')
        for sid in NAMED_STEM_IDS:
            assert doc.getElementById(sid) is None, sid


SIDE = ('stem-up-side', 'stem-down-side')
MIDDLE = ('stem-up-middle', 'stem-down-middle')
MINIM = ('stem-minim-up', 'stem-minim-down')


class TestCheckStemChoice:
    """check_stem_choice: each stop names the rect and the fix."""

    def stop(self, present, places, pair='ask'):
        with pytest.raises(inkex.AbortExtension) as err:
            check_stem_choice(set(present), places, pair)
        return str(err.value)

    @pytest.mark.parametrize('present,places,pair', [
        ((), 'both', 'ask'), (SIDE + MIDDLE, 'both', 'ask'), (SIDE, 'side', 'ask'),
        (SIDE + MIDDLE, 'side', 'ask'), (('stem-up-middle',), 'middle', 'ask'),
        (('stem-up', 'stem-down') + MINIM, 'unnamed', 'ask'), (('stem-up', 'stem-down'), 'both', 'side'),
    ])
    def test_allowed(self, present, places, pair):
        check_stem_choice(set(present), places, pair)

    @pytest.mark.parametrize('present,places,missing,place', [
        (('stem-up-middle',), 'side', 'stem-down-middle', 'middle'),
        (('stem-down-side',), 'middle', 'stem-up-side', 'side'),
    ])
    def test_half_named_pair_of_a_place_not_placed(self, present, places, missing, place):
        msg = self.stop(present, places)
        assert f"Missing stem placemarker: {missing}." in msg
        assert f'<rect id="{missing}">' in msg and f"delete {present[0]}" in msg
        assert f"includes the {place} stems" in msg

    @pytest.mark.parametrize('places', ['both', 'side', 'middle'])
    def test_unnamed_pair_left_at_stop_and_ask(self, places):
        msg = self.stop(('stem-up', 'stem-down'), places)
        assert 'stem-up, stem-down' in msg
        assert "\"This file's stem-up and stem-down are\" to Side stems or Middle stems" in msg
        assert "'One unnamed pair (stem-up, stem-down)'" in msg

    def test_named_stems_with_one_unnamed_pair(self):
        msg = self.stop(('stem-up-side', 'stem-down-middle'), 'unnamed')
        assert 'stem-up-side, stem-down-middle' in msg
        assert 'Choose a named place under Stems to place, or delete stem-up-side, stem-down-middle' in msg

    @pytest.mark.parametrize('present', [MINIM, SIDE + MINIM])
    def test_minim_pair_with_named_stems(self, present):
        msg = self.stop(present, 'both')
        assert 'stem-minim-up, stem-minim-down' in msg
        assert 'goes with the unnamed pair only' in msg
        assert "or choose 'One unnamed pair (stem-up, stem-down)'" in msg


def stem_ids(doc):
    return [e.get('id') for e in doc.iter() if e.get('id') in STEM_IDS]


class TestStemPlaces:
    """--stem_places: the stems each choice generates, and what it keeps."""

    FIXTURE = os.path.join(FIXTURES, 'notehead_basic.svg')

    @pytest.mark.parametrize('places,ids', [
        ('both', SIDE + MIDDLE), ('side', SIDE), ('middle', MIDDLE),
        ('unnamed', ('stem-up', 'stem-down')),
    ])
    def test_generated_ids(self, places, ids):
        doc = run_toolkit(self.FIXTURE, f'--stem_places={places}')
        assert sorted(stem_ids(doc)) == sorted(ids)

    def test_side_stems_go_where_the_unnamed_pair_goes(self):
        named = run_toolkit(self.FIXTURE, '--stem_places=side')
        unnamed = run_toolkit(self.FIXTURE, UNNAMED)
        assert rect_of(named, 'stem-up-side') == rect_of(unnamed, 'stem-up')
        assert rect_of(named, 'stem-down-side') == rect_of(unnamed, 'stem-down')

    def test_middle_stems_meet_the_outline_on_the_centre_line(self):
        # notehead_basic is the ellipse 240 x 200: stems 200/9 wide
        doc = run_toolkit(self.FIXTURE, '--stem_places=middle')
        w = 200.0 / 9.0
        x, y, width, height = rect_of(doc, 'stem-up-middle')
        assert (x, width, height) == pytest.approx((-w / 2, w, 350.0))
        commands = parse_and_normalize(doc.getElementById('notehead').get('d'))
        up, down = middle_stem_ends(commands, w / 2)
        assert y + height == pytest.approx(up)
        assert rect_of(doc, 'stem-down-middle')[1] == pytest.approx(down)
        # Just below the ellipse's top, where its edge meets the stem's corners
        assert -100.0 < up < -98.0

    def test_colours(self):
        doc = run_toolkit(self.FIXTURE, '--color_stem_up=#112233', '--color_stem_down=#445566')
        for sid in SIDE + MIDDLE:
            colour = '#112233' if sid.startswith('stem-up') else '#445566'
            assert doc.getElementById(sid).get('style') == f'fill:{colour};stroke:none', sid

    def test_kept_where_it_is(self, tmp_path):
        doc = run_toolkit(self.FIXTURE)
        doc.getElementById('stem-up-middle').set('x', '30')
        doc = rerun_toolkit(doc, tmp_path)
        assert rect_of(doc, 'stem-up-middle')[0] == 30.0

    def test_whole_pair_of_a_place_not_chosen_is_left_alone(self, tmp_path):
        both = run_toolkit(self.FIXTURE)
        doc = rerun_toolkit(both, tmp_path, '--stem_places=side')
        assert sorted(stem_ids(doc)) == sorted(SIDE + MIDDLE)
        assert rect_of(doc, 'stem-up-middle') == rect_of(both, 'stem-up-middle')

    def test_placemarkers_off_removes_every_stem(self, tmp_path):
        doc = rerun_toolkit(run_toolkit(self.FIXTURE), tmp_path, '--stem_placemarkers=false')
        assert stem_ids(doc) == []

    def test_a_stop_changes_nothing(self, tmp_path, capsys):
        source = pathlib.Path(FIXTURES, 'notehead_minim.svg').read_bytes()
        path = tmp_path / 'minim.svg'
        path.write_bytes(source)
        out = io.BytesIO()
        with pytest.raises(SystemExit):
            MusicGlyphToolkit().run([str(path)], output=out)
        assert out.getvalue() == b'' and path.read_bytes() == source
        assert 'goes with the unnamed pair only' in capsys.readouterr().err


class TestUnnamedPairRenames:
    """unnamed_pair_renames: stem-up and stem-down take a place's names when asked."""

    PAIR = {'stem-up', 'stem-down'}

    @pytest.mark.parametrize('pair,ids', [('side', SIDE), ('middle', MIDDLE)])
    def test_to_each_place(self, pair, ids):
        assert unnamed_pair_renames(self.PAIR, 'both', pair) == dict(zip(('stem-up', 'stem-down'), ids))

    @pytest.mark.parametrize('places,pair', [('both', 'ask'), ('unnamed', 'side'), ('unnamed', 'middle')])
    def test_nothing_renamed(self, places, pair):
        assert unnamed_pair_renames(self.PAIR, places, pair) == {}

    def test_only_what_is_there(self):
        assert unnamed_pair_renames({'stem-down'}, 'side', 'middle') == {'stem-down': 'stem-down-middle'}

    def test_a_name_the_file_has_stops(self):
        with pytest.raises(inkex.AbortExtension, match='both stem-up and stem-up-middle'):
            unnamed_pair_renames(self.PAIR | {'stem-up-middle'}, 'both', 'middle')


class TestStemNameDisagreement:
    """stem_name_disagreement: the message, and None when name and place agree."""

    def test_agree(self):
        assert stem_name_disagreement('stem-up-side', (100.0, -350.0, 20.0, 350.0), -120.0, 120.0) is None
        assert stem_name_disagreement('stem-up-middle', (-10.0, -440.0, 20.0, 350.0), -120.0, 120.0) is None

    def test_side_named_in_the_middle(self):
        msg = stem_name_disagreement('stem-up-side', (-8.0, -440.0, 20.0, 350.0), -120.0, 120.0)
        assert msg == ("stem-up-side is named for the side, but its centre (x = 0.02) is nearer "
                       "the notehead's centre line than its edge: it reads as a middle stem. "
                       "Nothing was renamed or moved. If it is a middle stem, give it the id stem-up-middle.")

    def test_middle_named_at_an_edge(self):
        msg = stem_name_disagreement('stem-down-middle', (-120.0, 0.0, 20.0, 350.0), -120.0, 120.0)
        assert "stem-down-middle is named for the middle, but its centre (x = -1.1)" in msg
        assert "nearer the notehead's edge than its centre line: it reads as a side stem" in msg
        assert msg.endswith("give it the id stem-down-side.")


class TestRenameAndWarn:
    """Renaming the unnamed pair when asked, and the message when a stem is dragged."""

    FIXTURE = os.path.join(FIXTURES, 'notehead_basic.svg')

    @pytest.mark.parametrize('pair,ids,generated', [('side', SIDE, MIDDLE), ('middle', MIDDLE, SIDE)])
    def test_rename_to_each_place(self, pair, ids, generated, tmp_path):
        unnamed = run_toolkit(self.FIXTURE, UNNAMED)
        doc = rerun_toolkit(unnamed, tmp_path, f'--unnamed_pair={pair}')
        assert rect_of(doc, ids[0]) == rect_of(unnamed, 'stem-up')
        assert rect_of(doc, ids[1]) == rect_of(unnamed, 'stem-down')
        assert sorted(stem_ids(doc)) == sorted(SIDE + MIDDLE)
        assert rect_of(doc, generated[0]) == rect_of(run_toolkit(self.FIXTURE), generated[0])

    def test_the_wrong_place_is_said(self, tmp_path, capsys):
        unnamed = run_toolkit(self.FIXTURE, UNNAMED)
        capsys.readouterr()
        doc = rerun_toolkit(unnamed, tmp_path, '--unnamed_pair=middle')
        err = capsys.readouterr().err
        assert 'stem-up-middle is named for the middle' in err
        assert 'stem-down-middle is named for the middle' in err
        assert rect_of(doc, 'stem-up-middle') == rect_of(unnamed, 'stem-up')

    @pytest.mark.parametrize('sid,x,reading', [('stem-up-side', '-11', 'middle'),
                                               ('stem-down-middle', '-120', 'side')])
    def test_dragged_stem_is_said_and_nothing_else_changes(self, sid, x, reading, tmp_path, capsys):
        formatted = run_toolkit(self.FIXTURE)
        path = tmp_path / 'formatted.svg'
        path.write_bytes(formatted.tostring())
        undragged = update_bytes(path.read_bytes(), tmp_path)
        doc = inkex.load_svg(io.BytesIO(undragged)).getroot()
        next(e for e in doc.iter() if e.get('id') == sid).set('x', x)
        dragged = doc.tostring()
        capsys.readouterr()
        result = update_bytes(dragged, tmp_path)
        err = capsys.readouterr().err
        assert f'{sid} is named for the' in err and f'it reads as a {reading} stem' in err
        assert err.count('reads as') == 1
        # The canvas is formatted all the same: the dragged rect stays where it
        # was put, and nothing but the full view's width answers to it
        assert result == dragged or _without_full_view(result) == _without_full_view(dragged)
        assert rect_of(inkex.load_svg(io.BytesIO(result)).getroot(), sid)[0] == float(x)


def _without_full_view(svg_bytes):
    return re.sub(rb'<view id="full-view"[^>]*/>', b'', svg_bytes)


HERE = os.path.dirname(os.path.abspath(__file__))
DIALOGS = {'music_glyph_toolkit_notehead.inx': 'tab_notehead',
           'music_glyph_toolkit_glyph.inx': 'tab_glyph'}


def inx_params(name):
    """{name: param element} of one dialog."""
    root = inkex.etree.parse(os.path.join(HERE, name)).getroot()
    return {p.get('name'): p for p in root.iter()
            if isinstance(p.tag, str) and p.tag.endswith('}param')}


class TestInxMatchesArguments:
    """L3: every param of the two dialogs is an argument the extension
    declares, and back; each dialog fixes its own mode, hidden."""

    def test_inx_params_are_the_declared_arguments(self):
        params = set().union(*(inx_params(name) for name in DIALOGS))

        class Recorder:
            names = set()

            def add_argument(self, name, **_):
                self.names.add(name.lstrip('-'))

        recorder = Recorder()
        MusicGlyphToolkit().add_arguments(recorder)
        assert params == recorder.names
        assert 'strict_mclz' not in params
        assert 'output_format' not in params

    @pytest.mark.parametrize('name', sorted(DIALOGS))
    def test_each_dialog_fixes_its_own_mode_hidden(self, name):
        tab = inx_params(name)['active_tab']
        assert tab.text == DIALOGS[name]
        assert tab.get('gui-hidden') == 'true'

    def test_each_dialog_shows_only_its_own_height(self):
        assert 'glyph_semitones' not in inx_params('music_glyph_toolkit_notehead.inx')
        assert not {'nh_semitones', 'stem_placemarkers'} & set(inx_params('music_glyph_toolkit_glyph.inx'))


class TestInxVersionLabel:
    """Each dialog's first line names the version, and it is version.json's,
    so a release cannot ship a stale label."""

    @pytest.mark.parametrize('name', sorted(DIALOGS))
    def test_first_dialog_element_is_the_version_json_label(self, name):
        with open(os.path.join(HERE, 'version.json'), encoding='utf-8') as f:
            version = json.load(f)['version']
        root = inkex.etree.parse(os.path.join(HERE, name)).getroot()
        dialog = [e for e in root if isinstance(e.tag, str)
                  and e.tag.split('}')[-1] not in ('name', 'id')]
        first = dialog[0]
        assert first.tag.split('}')[-1] == 'label'
        assert first.text == f'Music Glyph Toolkit {version}'


# ── The check: format 1 (docs/glyph-svg-format.md) ───────────────────────────

SVG_NS = '{http://www.w3.org/2000/svg}'
APPLY_AGAIN = "Apply the formatter again"


def formatted(fixture='diamond_unformatted.svg', *options):
    """The formatter's output for a fixture, as a plain lxml tree to change and check."""
    doc = run_toolkit(os.path.join(FIXTURES, fixture), *options)
    return inkex.etree.fromstring(doc.tostring())


def by_id(root, eid):
    return next(el for el in root.iter() if el.get('id') == eid)


def add(parent, tag, **attrs):
    return inkex.etree.SubElement(parent, f'{SVG_NS}{tag}',
                                  {k.replace('_', '-'): v for k, v in attrs.items()})


def remove(root, eid):
    el = by_id(root, eid)
    el.getparent().remove(el)


class TestCheckGlyphSvg:
    """Each rule of format 1, kept and broken, with the line the check prints."""

    @pytest.mark.parametrize('fixture, options', [
        ('diamond_unformatted.svg', ()),
        ('diamond_unformatted.svg', ('--stem_places=side',)),
        ('diamond_unformatted.svg', ('--stem_places=middle',)),
        ('diamond_unformatted.svg', (UNNAMED,)),
        ('diamond_unformatted.svg', ('--stem_placemarkers=false',)),
        ('diamond_unformatted.svg', ('--include_lilypond_data=false',)),
        ('diamond_unformatted.svg', ('--active_tab=tab_glyph',)),
        ('notehead_minim.svg', (UNNAMED,)),
        ('notehead_arcs.svg', ('--round_decimals=0',)),
        ('glyph_mixed_commands.svg', ('--active_tab=tab_glyph', '--round_decimals=0')),
    ])
    def test_what_the_formatter_writes_keeps_every_rule(self, fixture, options):
        assert check_glyph_svg(formatted(fixture, *options)) == []

    def test_rule_1_root_is_svg(self):
        root = inkex.etree.fromstring(b'<html/>')
        assert check_glyph_svg(root) == [
            "<html>: rule 1: the root element is <html>, not <svg> in the SVG namespace. "
            "Save the drawing as an SVG file."]

    def test_rule_2_a_second_height_makes_a_glyph_file(self):
        root = formatted()
        by_id(root, 'hollow').set('data-semitone-height', '2.0')
        assert ("stem-up-side: rule 8: is a stem, and a glyph file has none. Delete it, "
                "or format the file with the Notehead Formatter.") in check_glyph_svg(root)

    def test_rule_3_a_shape_that_is_not_a_path(self):
        root = formatted()
        add(by_id(root, 'layer1'), 'circle', id='dot', cx='0', cy='0', r='5')
        assert check_glyph_svg(root) == [
            "dot: rule 3: is a <circle>, not a path. In Inkscape, select it and use "
            "Path > Object to Path (Ctrl+Shift+C)."]

    def test_rule_3_a_clone(self):
        root = formatted()
        add(by_id(root, 'layer1'), 'use', id='clone')
        assert check_glyph_svg(root) == [
            "clone: rule 3: is a <use>, not a path. In Inkscape, select it and use "
            "Edit > Clone > Unlink Clone."]

    def test_rule_3_a_foreign_object(self):
        root = formatted()
        foreign = add(by_id(root, 'layer1'), 'foreignObject', id='foreign',
                      x='0', y='0', width='10', height='10')
        inkex.etree.SubElement(foreign, '{http://www.w3.org/1999/xhtml}p').text = 'x'
        assert check_glyph_svg(root) == [
            "foreign: rule 3: is a <foreignObject>, not a path. Delete it, and redraw what "
            "it shows as paths."]

    def test_rule_3_the_guidelines_lines_are_not_shapes(self):
        root = formatted()
        assert root.find(f'.//{SVG_NS}line') is not None
        assert check_glyph_svg(root) == []

    def test_rule_3_a_file_with_no_path(self):
        root = formatted('glyph_multipath.svg', '--active_tab=tab_glyph')
        for path in root.findall(f'.//{SVG_NS}path'):
            path.getparent().remove(path)
        assert ("<svg>: rule 3: draws nothing: the file has no path. Draw the glyph as a path."
                in check_glyph_svg(root))

    def test_rule_4_strict_mclz(self):
        root = formatted()
        by_id(root, 'notehead').set('d', 'm 0 -100 l 112.5 100 l -112.5 100 l -112.5 -100 z')
        assert check_glyph_svg(root) == [
            "notehead: rule 4: has path data that is not only absolute M, L, C and Z. "
            f"{APPLY_AGAIN}, which rewrites every path that way."]

    def test_rule_5_no_transform(self):
        root = formatted()
        by_id(root, 'layer1').set('transform', 'translate(0,0)')
        assert check_glyph_svg(root) == [
            f"layer1: rule 5: has a transform. {APPLY_AGAIN}, which bakes it into the coordinates."]

    def test_rule_6_one_notehead(self):
        root = formatted()
        add(by_id(root, 'layer1'), 'path', id='notehead-copy', d='M 0.0 0.0 L 1.0 1.0 Z')
        assert check_glyph_svg(root) == [
            "notehead-copy: rule 6: has an id that contains 'notehead', which only the "
            "notehead has. Give it another id."]

    @pytest.mark.parametrize('word', ['notehead', 'hollow'])
    def test_rule_6_a_second_element_with_the_id(self, word):
        root = formatted()
        add(by_id(root, 'layer1'), 'path', id=word, d='M 0.0 0.0 L 1.0 1.0 Z')
        assert check_glyph_svg(root) == [
            f"{word}: rule 6: is a second element with the id '{word}', and a file has one. "
            "Give it another id, or delete it."]

    @pytest.mark.parametrize('word', ['notehead', 'hollow'])
    def test_rule_6_a_second_element_with_the_id_in_defs(self, word):
        root = formatted()
        defs = root.find(f'{SVG_NS}defs')
        if defs is None:
            defs = add(root, 'defs')
        root.insert(0, defs)  # before the layer, where Inkscape writes it
        add(defs, 'path', id=word, d='M 0.0 0.0 L 1.0 1.0 Z')
        assert check_glyph_svg(root) == [
            f"{word}: rule 6: is a second element with the id '{word}', and a file has one. "
            "Give it another id, or delete it."]

    def test_rule_6_a_formatted_notehead_copied(self):
        root = formatted()
        notehead = by_id(root, 'notehead')
        notehead.addnext(inkex.etree.fromstring(inkex.etree.tostring(notehead)))
        faults = check_glyph_svg(root)
        # Still a notehead file, so the copy's rule 6 fault comes first (its
        # data-lilypond-notehead is a rule 14 fault of its own)
        assert faults[0] == (
            "notehead: rule 6: is a second element with the id 'notehead', and a file has one. "
            "Give it another id, or delete it.")
        assert [f.split(': ')[1] for f in faults] == ['rule 6', 'rule 14']

    def test_rule_6_the_hollow_is_a_path(self):
        root = formatted()
        remove(root, 'hollow')
        add(by_id(root, 'layer1'), 'g', id='hollow')
        assert check_glyph_svg(root) == [
            "hollow: rule 6: is a <g>, not a path. In Inkscape, select it and use "
            "Path > Object to Path (Ctrl+Shift+C)."]

    @pytest.mark.parametrize('value, said', [
        (None, "no data-semitone-height"),
        ('25', "data-semitone-height '25'"),
        ('two', "data-semitone-height 'two'"),
    ])
    def test_rule_7_the_notehead_height(self, value, said):
        root = formatted()
        notehead = by_id(root, 'notehead')
        if value is None:
            del notehead.attrib['data-semitone-height']
        else:
            notehead.set('data-semitone-height', value)
        assert check_glyph_svg(root) == [
            f"notehead: rule 7: has {said}: it needs the height in semitones, a number from "
            "0.5 to 20. Apply the Notehead Formatter, which writes the height you give it."]

    def test_rule_7_one_height_on_every_glyph_path(self):
        root = formatted('diamond_unformatted.svg', '--active_tab=tab_glyph')
        by_id(root, 'hollow').set('data-semitone-height', '3.0')
        assert check_glyph_svg(root) == [
            "hollow: rule 7: has data-semitone-height 3, and notehead has 4: every path "
            "carries the one height. Apply the General Glyph Formatter again."]

    def test_rule_8_a_stem_that_is_not_a_rect(self):
        root = formatted()
        remove(root, 'stem-up-side')
        add(by_id(root, 'layer1'), 'path', id='stem-up-side',
            d='M 90.0 -350.0 L 112.5 -350.0 L 112.5 0.0 Z')
        assert ("stem-up-side: rule 8: is a <path>, not a rect. Delete it and draw it as a "
                "rectangle with the id 'stem-up-side'.") in check_glyph_svg(root)

    def test_rule_8_an_id_that_is_not_a_stems(self):
        root = formatted()
        add(by_id(root, 'layer1'), 'rect', id='stem-left', x='0', y='0', width='1', height='1')
        assert check_glyph_svg(root) == [
            "stem-left: rule 8: has an id that begins with stem-, and is not a stem's id "
            "(stem-up-side, stem-down-side, stem-up-middle, stem-down-middle, stem-up, "
            "stem-down, stem-minim-up, stem-minim-down). Give it another id."]

    def test_rule_8_a_rect_with_no_width(self):
        root = formatted()
        by_id(root, 'stem-up-side').set('width', '0')
        assert ("stem-up-side: rule 8: needs numbers for x, y, width and height, the width and "
                "height greater than 0. Draw it again as a rectangle with the id "
                "'stem-up-side'.") in check_glyph_svg(root)

    def test_rule_8_a_glyph_file_has_no_stems(self):
        root = formatted('diamond_unformatted.svg', '--active_tab=tab_glyph')
        add(by_id(root, 'layer1'), 'rect', id='stem-up', x='0', y='0', width='1', height='1')
        assert check_glyph_svg(root) == [
            "stem-up: rule 8: is a stem, and a glyph file has none. Delete it, or format the "
            "file with the Notehead Formatter."]

    def test_rule_9_a_named_pair_with_a_rect_missing(self):
        root = formatted()
        remove(root, 'stem-down-side')
        assert check_glyph_svg(root) == [
            "stem-up-side: rule 9: has no partner. Draw <rect id=\"stem-down-side\">, or "
            "delete stem-up-side."]

    def test_rule_9_the_unnamed_pair_with_a_rect_missing(self):
        root = formatted('diamond_unformatted.svg', UNNAMED)
        remove(root, 'stem-up')
        assert ("stem-down: rule 9: has no partner. Draw <rect id=\"stem-up\">, or "
                "delete stem-down.") in check_glyph_svg(root)

    def test_rule_10_named_and_unnamed_stems(self):
        root = formatted()
        for sid in ('stem-up', 'stem-down'):
            add(by_id(root, 'layer1'), 'rect', id=sid, x='0', y='0', width='1', height='1')
        assert check_glyph_svg(root) == [
            "stem-up: rule 10: is an unnamed stem, in a file with named stems (stem-up-side, "
            "stem-down-side, stem-up-middle, stem-down-middle). Delete stem-up, stem-down, "
            "or delete the named stems."]

    def test_rule_11_a_minim_stem_with_no_partner(self):
        root = formatted('notehead_minim.svg', UNNAMED)
        remove(root, 'stem-minim-down')
        assert ("stem-minim-up: rule 11: has no partner. Draw <rect id=\"stem-minim-down\">, "
                "or delete stem-minim-up.") in check_glyph_svg(root)

    def test_rule_11_the_minim_pair_beside_named_stems(self):
        root = formatted()
        for sid in ('stem-minim-up', 'stem-minim-down'):
            add(by_id(root, 'layer1'), 'rect', id=sid, x='0', y='0', width='1', height='1')
        assert check_glyph_svg(root) == [
            "stem-minim-up: rule 11: is a minim stem, in a file with named stems "
            "(stem-up-side, stem-down-side, stem-up-middle, stem-down-middle): the minim pair "
            "goes with the unnamed pair only. Delete stem-minim-up, stem-minim-down."]

    def test_rule_12_a_width_with_a_unit(self):
        root = formatted()
        root.set('width', '225px')
        assert check_glyph_svg(root) == [
            "svg1: rule 12: needs a plain number for width and height, and four for viewBox "
            "(width '225px', height '200.0', viewBox '-112.500 -100.000 225.000 200.000'). "
            f"{APPLY_AGAIN}, which fits the viewport to the drawing."]

    def test_rule_12_a_viewbox_not_centred(self):
        root = formatted()
        root.set('viewBox', '0 0 225 200')
        assert ("svg1: rule 12: has viewBox '0 0 225 200' for width 225 and height 200: the "
                "viewBox is '-w/2 -h/2 w h', for the width w and height h. "
                f"{APPLY_AGAIN}, which fits the viewport to the drawing.") in check_glyph_svg(root)

    def test_rule_12_a_height_that_is_not_the_semitones(self):
        root = formatted()
        by_id(root, 'notehead').set('data-semitone-height', '3.0')
        assert check_glyph_svg(root) == [
            "svg1: rule 12: has a viewport 200 high, and data-semitone-height 3 makes it 300. "
            f"{APPLY_AGAIN}, which fits the viewport to the drawing."]

    def test_rule_12_a_notehead_moved_off_centre(self):
        root = formatted('diamond_unformatted.svg', '--include_lilypond_data=false')
        by_id(root, 'notehead').set('d', 'M 10.0 -100.0 L 122.5 0.0 L 10.0 100.0 L -102.5 0.0 Z')
        assert check_glyph_svg(root) == [
            "svg1: rule 12: has a viewport 225 x 200, and the notehead is 225 x 200 centred on "
            "(10, 0): the viewport is the notehead's box, centred on (0, 0). "
            f"{APPLY_AGAIN}, which fits the viewport to the drawing."]

    def test_rule_12_within_two_units(self):
        root = formatted('diamond_unformatted.svg', '--include_lilypond_data=false')
        by_id(root, 'notehead').set('d', 'M 2.0 -100.0 L 114.5 0.0 L 2.0 100.0 L -110.5 0.0 Z')
        assert check_glyph_svg(root) == []

    def test_rule_13_no_full_view(self):
        root = formatted()
        remove(root, 'full-view')
        assert check_glyph_svg(root) == [
            f"svg1: rule 13: has no <view id=\"full-view\">. {APPLY_AGAIN}, which writes it."]

    def test_rule_13_a_full_view_that_misses_a_stem(self):
        root = formatted()
        by_id(root, 'full-view').set('viewBox', '-112.5 -100 225 200')
        assert check_glyph_svg(root) == [
            "full-view: rule 13: has viewBox '-112.5 -100 225 200', and the box holding the "
            "viewport and every stem is '-112.5 -440.123 225 880.247'. "
            f"{APPLY_AGAIN}, which writes it."]

    def test_rule_14_some_paths_without_their_data(self):
        root = formatted()
        del by_id(root, 'hollow').attrib['data-lilypond-hollow']
        assert check_glyph_svg(root) == [
            "hollow: rule 14: has no data-lilypond-hollow, and notehead has "
            "data-lilypond-notehead: every path has its LilyPond data, or none does. "
            f"{APPLY_AGAIN}, with Include LilyPond path data ticked or unticked."]

    def test_rule_14_data_the_kind_of_file_does_not_give(self):
        root = formatted('diamond_unformatted.svg', '--active_tab=tab_glyph')
        by_id(root, 'notehead').set('data-lilypond-notehead', "'(\n    (closepath))")
        assert check_glyph_svg(root) == [
            "notehead: rule 14: carries data-lilypond-notehead, which a glyph file does not "
            f"give it. {APPLY_AGAIN}, which writes only the file's own."]

    def test_rule_15_data_that_disagrees_with_its_path(self):
        root = formatted()
        notehead = by_id(root, 'notehead')
        notehead.set('data-lilypond-notehead',
                     notehead.get('data-lilypond-notehead').replace('(moveto 0.0 1.0)',
                                                                    '(moveto 0.1 1.0)'))
        assert check_glyph_svg(root) == [
            "notehead: rule 15: data-lilypond-notehead disagrees with the path at command 1 "
            f"(M in the path's d). {APPLY_AGAIN}, which writes it from the path."]

    def test_rule_15_data_that_is_not_a_lilypond_path(self):
        root = formatted()
        by_id(root, 'hollow').set('data-lilypond-hollow', 'M 0 0 Z')
        assert check_glyph_svg(root) == [
            "hollow: rule 15: data-lilypond-hollow is not a LilyPond path: '( (moveto x y) "
            "(lineto x y) (curveto ...) (closepath)). "
            f"{APPLY_AGAIN}, which writes it from the path."]


class TestStrictMclz:
    @pytest.mark.parametrize('d', ['M 0 0 L 1 1 C 1 2 3 4 5 6 Z', 'M0,0L1,1Z', 'M -1.5e2 .5 Z'])
    def test_absolute_mlcz_is_strict(self, d):
        assert strict_mclz(d)

    @pytest.mark.parametrize('d', ['', 'm 0 0 l 1 1 z', 'M 0 0 1 1 Z', 'M 0 0 H 1 Z',
                                   'M 0 0 A 1 1 0 0 1 2 2', 'M 0 0 L 1 Z', 'M 0 0 L 1 1 x'])
    def test_anything_else_is_not(self, d):
        assert not strict_mclz(d)


class TestParseSchemePath:
    def test_reads_what_format_scheme_writes(self):
        commands = parse_and_normalize('M 80 0 C 80 -56 44 -100 0 -100 L -80 0 Z')
        assert parse_scheme_path(f"'(\n{format_scheme(commands)})") == [
            ('M', [0.8, -0.0]), ('C', [0.8, 0.56, 0.44, 1.0, 0.0, 1.0]),
            ('L', [-0.8, -0.0]), ('Z', [])]

    @pytest.mark.parametrize('text', ['', "((moveto 0 0))", "'((moveto 0))",
                                      "'((lineto 0 0) (arc 1 2))", "'((closepath)) x"])
    def test_anything_else_is_none(self, text):
        assert parse_scheme_path(text) is None


class TestSchemeDisagreement:
    COMMANDS = parse_and_normalize('M 0 -100 L 112.5 0 L 0 100 Z')

    def test_format_schemes_own_value_agrees(self):
        assert scheme_disagreement(f"'(\n{format_scheme(self.COMMANDS)})", self.COMMANDS) is None

    def test_spacing_does_not_matter(self):
        assert scheme_disagreement("'((moveto 0 1)(lineto 1.125 0)(lineto 0 -1)(closepath))",
                                   self.COMMANDS) is None

    def test_a_missing_command(self):
        assert scheme_disagreement("'((moveto 0 1) (closepath))", self.COMMANDS) == \
            "has 2 commands, and the path has 4"

    def test_a_number_off_by_more_than_the_rounding(self):
        assert scheme_disagreement("'((moveto 0 1) (lineto 1.1252 0) (lineto 0 -1) (closepath))",
                                   self.COMMANDS) == \
            "disagrees with the path at command 2 (L in the path's d)"


class TestCheckFile:
    def test_a_formatted_file_has_no_fault(self, tmp_path):
        path = tmp_path / 'ok.svg'
        path.write_bytes(inkex.etree.tostring(formatted()))
        assert check_file(path) == []

    def test_a_file_that_is_not_xml(self, tmp_path):
        path = tmp_path / 'bad.svg'
        path.write_text('not xml', encoding='utf-8')
        [line] = check_file(path)
        assert line.startswith(f"{path}: rule 1: cannot be read as XML (")
        assert line.endswith("). Save the drawing as an SVG file.")


class TestCheckMain:
    """--check: reads one file, writes none, and says so in its exit code."""

    def test_exit_0_and_silent_for_a_file_that_keeps_every_rule(self, tmp_path, capsys):
        path = tmp_path / 'ok.svg'
        path.write_bytes(inkex.etree.tostring(formatted()))
        before = path.read_bytes()
        assert check_main([str(path)]) == 0
        assert capsys.readouterr().out == ''
        assert path.read_bytes() == before
        assert os.listdir(tmp_path) == ['ok.svg']

    def test_exit_1_and_one_line_for_each_fault(self, tmp_path, capsys):
        path = tmp_path / 'raw.svg'
        before = pathlib.Path(FIXTURES, 'notehead_minim.svg').read_bytes()
        path.write_bytes(before)
        assert check_main([str(path)]) == 1
        assert capsys.readouterr().out.splitlines() == [
            "notehead: rule 7: has no data-semitone-height: it needs the height in semitones, "
            "a number from 0.5 to 20. Apply the Notehead Formatter, which writes the height "
            "you give it.",
            f"<svg>: rule 13: has no <view id=\"full-view\">. {APPLY_AGAIN}, which writes it."]
        assert path.read_bytes() == before

    @pytest.mark.parametrize('args', [[], ['a.svg', 'b.svg']])
    def test_exit_2_for_anything_but_one_file(self, args, capsys):
        assert check_main(args) == 2
        assert capsys.readouterr().err == "usage: python music_glyph_toolkit.py --check <file.svg>\n"
