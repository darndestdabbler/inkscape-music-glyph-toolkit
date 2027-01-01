#!/usr/bin/env python3
"""
Music Glyph Toolkit — Inkscape extension for music notation SVG normalization.

Pipeline architecture:
    parse_and_normalize(d_str)  →  List[Tuple[str, List[float]]]
                                          ↓
                             ┌────────────┴────────────┐
                             ↓                         ↓
                format_svg_d(commands)        format_scheme(commands)
                  → "M 10 20 C ..."             → "(moveto 0.1 -0.2)\\n..."

All SVG path commands (S, Q, T, A, H, V, relative) are normalized to
absolute M, C, L, Z only. The two formatters produce either an SVG `d`
attribute string or LilyPond Scheme path syntax from the same intermediate
representation.
"""
import inkex
import re
import math
import os
import sys
from inkex import PathElement


# Optional user-drawn minim stem placemarkers (both or neither)
MINIM_STEM_IDS = ('stem-minim-up', 'stem-minim-down')

# The one unnamed pair, which the toolkit before 1.2.0 placed at the side
UNNAMED_STEM_IDS = ('stem-up', 'stem-down')

# The stems named for their place, in the .ly's order: side up, side down,
# middle up, middle down
NAMED_STEM_IDS = ('stem-up-side', 'stem-down-side', 'stem-up-middle', 'stem-down-middle')

# IDs that the toolkit manages — used to skip during MCLZ normalization
STEM_IDS = {*UNNAMED_STEM_IDS, *NAMED_STEM_IDS, *MINIM_STEM_IDS}
GUIDELINES_LAYER_ID = 'guidelines-layer'
FULL_VIEW_ID = 'full-view'

# IDs managed by the toolkit that should be excluded from path processing
MANAGED_IDS = STEM_IDS | {GUIDELINES_LAYER_ID, FULL_VIEW_ID}

# Standard stem height in semitone-grid units
STEM_HEIGHT = 350.0


# ═══════════════════════════════════════════════════════════════════════════════
#  Color helpers: extract existing colors and choose contrasting guideline pair
# ═══════════════════════════════════════════════════════════════════════════════

def parse_hex_color(style_str):
    """Extract hex color(s) from an SVG style string.
    
    Looks for fill: and stroke: properties and returns a list of
    (R, G, B) tuples (0–255) for any hex colors found.
    """
    colors = []
    if not style_str:
        return colors
    for match in re.finditer(r'#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b', style_str):
        h = match.group(1)
        if len(h) == 3:
            h = h[0]*2 + h[1]*2 + h[2]*2
        colors.append((int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)))
    return colors


def color_distance(c1, c2):
    """Perceptual color distance (weighted Euclidean in RGB).
    
    Uses human-eye weighting: green sensitivity > red > blue.
    """
    dr = c1[0] - c2[0]
    dg = c1[1] - c2[1]
    db = c1[2] - c2[2]
    return math.sqrt(2 * dr*dr + 4 * dg*dg + 3 * db*db)


def rgb_to_hex(r, g, b):
    """Convert RGB tuple to hex string."""
    return f"#{r:02X}{g:02X}{b:02X}"


# Candidate guideline colors — bright, saturated, spread across the hue wheel
GUIDELINE_CANDIDATES = [
    (255,   0,   0),  # red
    (  0, 255,   0),  # green
    (  0,   0, 255),  # blue
    (255, 255,   0),  # yellow
    (  0, 255, 255),  # cyan
    (255,   0, 255),  # magenta
    (255, 128,   0),  # orange
    (128,   0, 255),  # purple
    (  0, 255, 128),  # spring green
    (255,   0, 128),  # rose
    (  0, 128, 255),  # sky blue
    (128, 255,   0),  # chartreuse
]


def pick_guideline_colors(existing_colors):
    """Choose two colors that contrast well against all existing colors.
    
    Selects the pair from GUIDELINE_CANDIDATES that maximizes the minimum
    perceptual distance to any existing color, while also being distinct
    from each other.
    
    Args:
        existing_colors: list of (R, G, B) tuples from the glyph elements.
        
    Returns:
        (hex1, hex2): Two hex color strings for the guideline line pair.
    """
    # Always include black and white as "existing" (canvas background + typical fill)
    all_existing = list(existing_colors) + [(0, 0, 0), (255, 255, 255)]
    
    candidates = GUIDELINE_CANDIDATES
    
    # Score each candidate by its minimum distance to any existing color
    def min_dist(c):
        return min(color_distance(c, e) for e in all_existing)
    
    # Sort candidates by contrast (best first)
    ranked = sorted(candidates, key=min_dist, reverse=True)
    
    # Pick the best candidate
    color_a = ranked[0]
    
    # Pick the second-best that is also distinct from color_a
    color_b = None
    for c in ranked[1:]:
        if color_distance(c, color_a) > 200:  # ensure they're visually distinct
            color_b = c
            break
    if color_b is None:
        color_b = ranked[1]
    
    return rgb_to_hex(*color_a), rgb_to_hex(*color_b)


# ═══════════════════════════════════════════════════════════════════════════════
#  Math helpers: arc and quadratic → cubic Bézier conversion
# ═══════════════════════════════════════════════════════════════════════════════
def _arc_to_beziers(angle_start, angle_extent):
    """Generate cubic Bézier control points for a unit-circle arc.

    Uses the standard Maisonobe/kappa tangent-based approximation for arcs
    up to π/2.  Returns a flat list of coordinates:
    [cp1x, cp1y, cp2x, cp2y, epx, epy, ...] with 6 values per segment.

    The control-point distance from each endpoint is::

        kappa = (4/3) * tan(segment_angle / 4)

    which is equivalent to ``(4/3) * sin(a/2) / (1 + cos(a/2))`` — the
    standard formula for cubic Bézier approximation of circular arcs.
    """
    n_segs = max(1, int(math.ceil(abs(angle_extent) / (math.pi / 2))))
    d_angle = angle_extent / n_segs
    points = []
    angle = angle_start

    # Standard kappa coefficient (Maisonobe formula).
    # For a quarter-circle (π/2) this gives the well-known
    # value ≈ 0.5522847498.
    kappa = (4.0 / 3.0) * math.tan(d_angle / 4.0)

    for _ in range(n_segs):
        cos1 = math.cos(angle)
        sin1 = math.sin(angle)
        cos2 = math.cos(angle + d_angle)
        sin2 = math.sin(angle + d_angle)

        # CP1 = P1 + kappa * tangent_at_P1;  tangent at (cos,sin) = (-sin,cos)
        cp1x = cos1 - kappa * sin1
        cp1y = sin1 + kappa * cos1
        # CP2 = P2 - kappa * tangent_at_P2
        cp2x = cos2 + kappa * sin2
        cp2y = sin2 - kappa * cos2
        # End point
        epx = cos2
        epy = sin2

        points.extend([cp1x, cp1y, cp2x, cp2y, epx, epy])
        angle += d_angle

    return points


def arc_to_curves(x1, y1, rx, ry, phi_deg, large_arc, sweep, x2, y2):
    """Convert an SVG elliptical arc to one or more cubic Bézier curves.

    Implements the SVG arc parameterization algorithm (F.6.5/F.6.6) to find
    the ellipse center, generates Bézier control points on a **unit circle**,
    then applies the full affine transform (scale → rotate → translate) to
    map them onto the actual ellipse.  This two-phase approach (matching the
    Android/Java SVG reference implementation) is more numerically stable
    than scaling during generation.

    The final endpoint of the last segment is snapped to the exact target
    coordinates ``(x2, y2)`` to eliminate accumulated floating-point drift.

    Edge cases:
        - Coincident endpoints → empty list
        - Zero radius → [('L', [x2, y2])]
        - Negative radii → treated as positive (per SVG spec)
        - Zero angular extent → [('L', [x2, y2])]
    """
    # --- Edge cases (per SVG spec) ---
    if x1 == x2 and y1 == y2:
        return []
    if rx == 0 or ry == 0:
        return [('L', [x2, y2])]
    rx, ry = abs(rx), abs(ry)

    # --- Step 1: Compute (x1', y1') ---
    phi = math.radians(phi_deg % 360.0)
    cos_phi = math.cos(phi)
    sin_phi = math.sin(phi)
    dx = (x1 - x2) / 2.0
    dy = (y1 - y2) / 2.0
    x1p = cos_phi * dx + sin_phi * dy
    y1p = -sin_phi * dx + cos_phi * dy

    # --- Ensure radii are large enough (tolerance-based, per Java ref) ---
    rx_sq = rx * rx
    ry_sq = ry * ry
    x1p_sq = x1p * x1p
    y1p_sq = y1p * y1p
    radii_check = x1p_sq / rx_sq + y1p_sq / ry_sq
    if radii_check > 0.99999:
        radii_scale = math.sqrt(radii_check) * 1.00001
        rx *= radii_scale
        ry *= radii_scale
        rx_sq = rx * rx
        ry_sq = ry * ry

    # --- Step 2: Compute transformed centre (cxp, cyp) ---
    sign = -1.0 if (large_arc == sweep) else 1.0
    sq = ((rx_sq * ry_sq) - (rx_sq * y1p_sq) - (ry_sq * x1p_sq)) / \
         ((rx_sq * y1p_sq) + (ry_sq * x1p_sq))
    sq = max(0.0, sq)
    coef = sign * math.sqrt(sq)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * -(ry * x1p / rx)

    # --- Step 3: Compute actual centre (cx, cy) ---
    sx2 = (x1 + x2) / 2.0
    sy2 = (y1 + y2) / 2.0
    cx = sx2 + (cos_phi * cxp - sin_phi * cyp)
    cy = sy2 + (sin_phi * cxp + cos_phi * cyp)

    # --- Step 4: Compute start angle and angular extent ---
    def _vec_angle(ux, uy, vx, vy):
        n = math.sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy))
        if n == 0:
            return 0.0
        c = max(-1.0, min(1.0, (ux * vx + uy * vy) / n))
        a = math.acos(c)
        return -a if (ux * vy - uy * vx < 0) else a

    theta1 = _vec_angle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = _vec_angle(
        (x1p - cxp) / rx, (y1p - cyp) / ry,
        (-x1p - cxp) / rx, (-y1p - cyp) / ry,
    )

    # Zero extent — degenerate arc, emit a line (per Java ref)
    if dtheta == 0:
        return [('L', [x2, y2])]

    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    # --- Generate unit-circle Béziers, then transform ---
    bezier_pts = _arc_to_beziers(theta1, dtheta)

    # Apply affine transform: scale(rx, ry) → rotate(phi) → translate(cx, cy)
    for i in range(0, len(bezier_pts), 2):
        px = bezier_pts[i] * rx
        py = bezier_pts[i + 1] * ry
        bezier_pts[i] = cos_phi * px - sin_phi * py + cx
        bezier_pts[i + 1] = sin_phi * px + cos_phi * py + cy

    # Snap final endpoint to exact target (eliminates accumulated FP drift)
    if len(bezier_pts) >= 2:
        bezier_pts[-2] = x2
        bezier_pts[-1] = y2

    # --- Build curve tuples ---
    curves = []
    for i in range(0, len(bezier_pts), 6):
        curves.append(('C', [
            bezier_pts[i],     bezier_pts[i + 1],
            bezier_pts[i + 2], bezier_pts[i + 3],
            bezier_pts[i + 4], bezier_pts[i + 5],
        ]))

    return curves

def quadratic_to_cubic(x0, y0, x1, y1, x2, y2):
    """Elevate a quadratic Bézier to a cubic using the 2/3 rule.

    Returns (cx1, cy1, cx2, cy2, x2, y2) — the cubic control points and endpoint.
    """
    return (x0 + 2/3 * (x1 - x0), y0 + 2/3 * (y1 - y0),
            x2 + 2/3 * (x1 - x2), y2 + 2/3 * (y1 - y2), x2, y2)


def _cubic_axis_extremes(p0, p1, p2, p3):
    """Find parameter values where a cubic Bézier has an extremum on one axis.

    Given four scalar control values (e.g. all X or all Y coordinates),
    solves dx/dt = 0 for the cubic Bézier and returns the (t, value) pairs
    for any roots in the open interval (0, 1).

    The derivative of B(t) = (1-t)³p0 + 3(1-t)²t·p1 + 3(1-t)t²·p2 + t³·p3
    is: B'(t) = 3[(1-t)²(p1-p0) + 2(1-t)t(p2-p1) + t²(p3-p2)]
    which is a quadratic: At² + Bt + C = 0 where
        a = p1-p0,  b = p2-p1,  c = p3-p2
        A = a - 2b + c,  B = 2(b - a),  C = a
    """
    a = p1 - p0
    b = p2 - p1
    c = p3 - p2
    A = a - 2*b + c
    B = 2*(b - a)
    C = a

    roots = []
    if abs(A) < 1e-12:
        # Linear: Bt + C = 0
        if abs(B) > 1e-12:
            t = -C / B
            if 0 < t < 1:
                roots.append(t)
    else:
        disc = B*B - 4*A*C
        if disc >= 0:
            sqrt_disc = math.sqrt(disc)
            for t in [(-B + sqrt_disc) / (2*A), (-B - sqrt_disc) / (2*A)]:
                if 0 < t < 1:
                    roots.append(t)

    # Evaluate the cubic at each root
    results = []
    for t in roots:
        s = 1 - t
        val = s*s*s*p0 + 3*s*s*t*p1 + 3*s*t*t*p2 + t*t*t*p3
        results.append((t, val))
    return results


def path_extreme_points(commands):
    """Find the true geometric extreme points of a normalized MCLZ path.

    Examines every segment (lines and cubic Béziers) and returns
    (x, y) for every point that could be an X or Y extreme — including
    points along curves where the derivative is zero.

    Args:
        commands: List of (cmd, args) tuples from parse_and_normalize().

    Returns:
        List of (x, y) tuples: all endpoints plus all curve extremes.
    """
    points = []
    cx, cy = 0.0, 0.0  # current point

    for cmd, args in commands:
        if cmd == 'M':
            cx, cy = args[0], args[1]
            points.append((cx, cy))

        elif cmd == 'L':
            cx, cy = args[0], args[1]
            points.append((cx, cy))

        elif cmd == 'C':
            x1, y1, x2, y2, x3, y3 = args
            # Check for X extremes along the curve
            for _t, xval in _cubic_axis_extremes(cx, x1, x2, x3):
                s = 1 - _t
                yval = s*s*s*cy + 3*s*s*_t*y1 + 3*s*_t*_t*y2 + _t*_t*_t*y3
                points.append((xval, yval))
            # Check for Y extremes along the curve
            for _t, yval in _cubic_axis_extremes(cy, y1, y2, y3):
                s = 1 - _t
                xval = s*s*s*cx + 3*s*s*_t*x1 + 3*s*_t*_t*x2 + _t*_t*_t*x3
                points.append((xval, yval))
            # Always include the endpoint
            cx, cy = x3, y3
            points.append((cx, cy))

        elif cmd == 'Z':
            pass  # Z returns to start, no new extreme

    return points


def _bezier(p0, p1, p2, p3, t):
    s = 1 - t
    return s*s*s*p0 + 3*s*s*t*p1 + 3*s*t*t*p2 + t*t*t*p3


def centre_line_crossings(commands, x=0.0):
    """Find where the vertical line at x crosses a normalized MCLZ outline.

    Each line is solved directly. Each cubic is split where its x turns
    back (its x extremes), so x is monotonic on every piece, and each piece
    that reaches x is solved by bisection to the precision of a float.

    Args:
        commands: List of (cmd, args) tuples from parse_and_normalize().
        x: The vertical line's x.

    Returns:
        (top, bottom): the smallest and largest SVG y of the crossings (the
        highest and lowest points, SVG y pointing down), or None when the
        line misses the outline.
    """
    ys = []
    eps = 1e-9

    def solve(fx, fy, t0, t1):
        a, b = fx(t0) - x, fx(t1) - x
        if abs(a) < eps:
            ys.append(fy(t0))
        if abs(b) < eps:
            ys.append(fy(t1))
        if a * b < 0 and abs(a) >= eps and abs(b) >= eps:
            for _ in range(80):
                m = (t0 + t1) / 2
                if (fx(m) - x) * a > 0:
                    t0 = m
                else:
                    t1 = m
            ys.append(fy((t0 + t1) / 2))

    start = cur = (0.0, 0.0)
    for cmd, args in commands:
        if cmd == 'M':
            start = cur = (args[0], args[1])
            continue
        if cmd == 'Z':
            end = start
        else:
            end = (args[-2], args[-1])
        if cmd in ('L', 'Z'):
            (x0, y0), (x1, y1) = cur, end
            solve(lambda t: x0 + (x1 - x0) * t, lambda t: y0 + (y1 - y0) * t, 0.0, 1.0)
        elif cmd == 'C':
            xs = (cur[0], args[0], args[2], end[0])
            yc = (cur[1], args[1], args[3], end[1])
            cuts = [0.0] + sorted(t for t, _ in _cubic_axis_extremes(*xs)) + [1.0]
            for t0, t1 in zip(cuts, cuts[1:]):
                solve(lambda t: _bezier(*xs, t), lambda t: _bezier(*yc, t), t0, t1)
        cur = end

    if not ys:
        return None
    return min(ys), max(ys)


def middle_stem_ends(commands, half_width):
    """Where a middle stem, centred on x = 0, meets the notehead (design rule B).

    Across the stem's width, -half_width..+half_width, the up stem's bottom
    goes on the lowest point of the outline's top edge and the down stem's
    top on the highest point of its bottom edge, so both of a stem's corners
    touch the notehead. The edge's turning points in the width are its
    vertices and its y extremes, which path_extreme_points lists, so the
    width's two ends and those points are the only places to look.

    Returns:
        (up_bottom_y, down_top_y) in SVG y, or None when no vertical in the
        width crosses the outline.
    """
    candidates = {-half_width, 0.0, half_width}
    candidates.update(px for px, _ in path_extreme_points(commands)
                      if -half_width < px < half_width)
    found = [c for c in (centre_line_crossings(commands, cx) for cx in sorted(candidates)) if c]
    if not found:
        return None
    return max(top for top, _ in found), min(bottom for _, bottom in found)


def stem_place_from_position(rect, left, right):
    """Read a stem's place from where its rect is.

    Args:
        rect: (x, y, width, height) of the stem.
        left, right: the notehead box's edges; its centre line is x = 0.

    Returns:
        'side' when the rect's centre is nearer the box edge on its side
        than the centre line, 'middle' otherwise (exactly halfway, too).
    """
    cx = rect[0] + rect[2] / 2.0
    edge = right if cx > 0 else left
    return 'side' if abs(cx - edge) < abs(cx) else 'middle'

# ═══════════════════════════════════════════════════════════════════════════════
#  Core pipeline: parse → normalize → format
# ═══════════════════════════════════════════════════════════════════════════════

def parse_and_normalize(d_str):
    """Parse SVG path `d` string and normalize to absolute M/C/L/Z commands.
    
    Returns:
        List[Tuple[str, List[float]]]: e.g. [('M', [x, y]), ('C', [x1,y1,x2,y2,x,y]), ('Z', [])]
    """
    number = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
    token_pattern = re.compile(rf'([MmZzLlHhVvCcSsQqTtAa])|({number})')
    # Anything that is not a command, a number or a separator is an error, not
    # something to skip: skipping it can shift an arc's flags and drop the arc
    stray = re.sub(r'[\s,]', '', token_pattern.sub('', d_str))
    if stray:
        raise inkex.AbortExtension(
            f"Path data has characters that are not SVG path syntax: '{stray}'.\n\n"
            f"In: {d_str[:120]}"
        )
    # Numbers keep their text: an arc flag is one character of it ('10100' is 1, 0, 100)
    tokens = []
    for match in token_pattern.finditer(d_str):
        cmd, num = match.groups()
        if cmd: tokens.append(('cmd', cmd))
        elif num: tokens.append(('num', num))
        
    commands = []
    current_x, current_y, start_x, start_y = 0.0, 0.0, 0.0, 0.0
    last_control_x, last_control_y = 0.0, 0.0
    last_command = None
    
    i = 0
    def get_nums(count):
        nonlocal i
        nums = []
        for _ in range(count):
            if i < len(tokens) and tokens[i][0] == 'num':
                nums.append(float(tokens[i][1]))
                i += 1
            else: nums.append(0.0)
        return nums

    def get_flag(arc):
        """Read one arc flag: the first character of the next number, the
        rest of which is put back as the next number."""
        nonlocal i
        text = tokens[i][1] if i < len(tokens) and tokens[i][0] == 'num' else ''
        rest = text[1:]
        if text[:1] not in ('0', '1') or (rest and not re.fullmatch(number, rest)):
            raise inkex.AbortExtension(
                f"Arc '{arc} ...' has a flag that is not 0 or 1 ('{text}').\n\n"
                "Each arc needs a large-arc flag and a sweep flag of 0 or 1."
            )
        if rest:
            tokens[i] = ('num', rest)
        else:
            i += 1
        return text[0] == '1'

    while i < len(tokens):
        if tokens[i][0] == 'cmd':
            cmd = tokens[i][1]
            i += 1
        else:
            cmd = 'L' if last_command in ('M', 'm') else last_command
            
        if cmd in ('M', 'm'):
            nums = get_nums(2)
            current_x = current_x + nums[0] if cmd == 'm' else nums[0]
            current_y = current_y + nums[1] if cmd == 'm' else nums[1]
            start_x, start_y = current_x, current_y
            commands.append(('M', [current_x, current_y]))
            last_command = cmd
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(2)
                current_x = current_x + nums[0] if cmd == 'm' else nums[0]
                current_y = current_y + nums[1] if cmd == 'm' else nums[1]
                commands.append(('L', [current_x, current_y]))
                
        elif cmd in ('L', 'l'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(2)
                current_x = current_x + nums[0] if cmd == 'l' else nums[0]
                current_y = current_y + nums[1] if cmd == 'l' else nums[1]
                commands.append(('L', [current_x, current_y]))
            last_command = cmd
            
        elif cmd in ('H', 'h'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(1)
                current_x = current_x + nums[0] if cmd == 'h' else nums[0]
                commands.append(('L', [current_x, current_y]))
            last_command = cmd
            
        elif cmd in ('V', 'v'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(1)
                current_y = current_y + nums[0] if cmd == 'v' else nums[0]
                commands.append(('L', [current_x, current_y]))
            last_command = cmd
            
        elif cmd in ('C', 'c'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(6)
                if cmd == 'c':
                    x1, y1 = current_x + nums[0], current_y + nums[1]
                    x2, y2 = current_x + nums[2], current_y + nums[3]
                    x, y = current_x + nums[4], current_y + nums[5]
                else:
                    x1, y1, x2, y2, x, y = nums
                commands.append(('C', [x1, y1, x2, y2, x, y]))
                last_control_x, last_control_y = x2, y2
                current_x, current_y = x, y
            last_command = cmd
            
        elif cmd in ('S', 's'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(4)
                if last_command in ('C', 'c', 'S', 's'):
                    x1, y1 = 2 * current_x - last_control_x, 2 * current_y - last_control_y
                else:
                    x1, y1 = current_x, current_y
                if cmd == 's':
                    x2, y2 = current_x + nums[0], current_y + nums[1]
                    x, y = current_x + nums[2], current_y + nums[3]
                else:
                    x2, y2, x, y = nums
                commands.append(('C', [x1, y1, x2, y2, x, y]))
                last_control_x, last_control_y = x2, y2
                current_x, current_y = x, y
                last_command = cmd
            
        elif cmd in ('Q', 'q'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(4)
                if cmd == 'q':
                    x1, y1 = current_x + nums[0], current_y + nums[1]
                    x, y = current_x + nums[2], current_y + nums[3]
                else:
                    x1, y1, x, y = nums
                cubic = quadratic_to_cubic(current_x, current_y, x1, y1, x, y)
                commands.append(('C', list(cubic)))
                last_control_x, last_control_y = x1, y1
                current_x, current_y = x, y
            last_command = cmd
            
        elif cmd in ('T', 't'):
            while i < len(tokens) and tokens[i][0] == 'num':
                nums = get_nums(2)
                if last_command in ('Q', 'q', 'T', 't'):
                    x1, y1 = 2 * current_x - last_control_x, 2 * current_y - last_control_y
                else:
                    x1, y1 = current_x, current_y
                if cmd == 't':
                    x, y = current_x + nums[0], current_y + nums[1]
                else:
                    x, y = nums
                cubic = quadratic_to_cubic(current_x, current_y, x1, y1, x, y)
                commands.append(('C', list(cubic)))
                last_control_x, last_control_y = x1, y1
                current_x, current_y = x, y
                last_command = cmd
            
        elif cmd in ('A', 'a'):
            while i < len(tokens) and tokens[i][0] == 'num':
                rx, ry, phi = get_nums(3)
                arc = f"{cmd} {rx:g} {ry:g} {phi:g}"
                large_arc, sweep = get_flag(arc), get_flag(arc)
                end = get_nums(2)
                if cmd == 'a':
                    x, y = current_x + end[0], current_y + end[1]
                else:
                    x, y = end
                arc_curves = arc_to_curves(current_x, current_y, rx, ry, phi, large_arc, sweep, x, y)
                commands.extend(arc_curves)
                current_x, current_y = x, y
            last_command = cmd
            
        elif cmd in ('Z', 'z'):
            commands.append(('Z', []))
            current_x, current_y = start_x, start_y
            last_command = cmd
        else:
            i += 1

    return commands


def format_svg_d(commands, decimals=3):
    """Format normalized commands as an SVG `d` attribute string.
    
    Args:
        commands: Output of parse_and_normalize().
        decimals: Decimal places for rounding coordinates.
    """
    parts = []
    for cmd, args in commands:
        rounded = [str(round(a, decimals)) for a in args]
        parts.append(f"{cmd} {' '.join(rounded)}" if rounded else cmd)
    return " ".join(parts)


def format_scheme(commands, scale=0.01, decimals=4):
    """Format normalized commands as LilyPond Scheme path syntax.
    
    Applies coordinate scaling (default /100: semitone units)
    and negates Y axis (SVG Y-down → LilyPond Y-up).
    
    Args:
        commands: Output of parse_and_normalize().
        scale: Coordinate scale factor (default 0.01).
        decimals: Decimal places for rounding coordinates.
    """
    lines = []
    for cmd, args in commands:
        if cmd == 'M':
            x, y = round(args[0] * scale, decimals), round(args[1] * scale, decimals)
            lines.append(f"    (moveto {x} {-y})")
        elif cmd == 'L':
            x, y = round(args[0] * scale, decimals), round(args[1] * scale, decimals)
            lines.append(f"    (lineto {x} {-y})")
        elif cmd == 'C':
            x1 = round(args[0] * scale, decimals)
            y1 = round(args[1] * scale, decimals)
            x2 = round(args[2] * scale, decimals)
            y2 = round(args[3] * scale, decimals)
            x  = round(args[4] * scale, decimals)
            y  = round(args[5] * scale, decimals)
            lines.append(f"    (curveto {x1} {-y1} {x2} {-y2} {x} {-y})")
        elif cmd == 'Z':
            lines.append("    (closepath)")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
#  Stem placemarker helpers
# ═══════════════════════════════════════════════════════════════════════════════

def stem_attachment_point(x, y, width, height, up):
    """Return the SVG point where a stem rect meets the notehead.

    Bottom-centre of an up rect, top-centre of a down rect.
    """
    return (x + width / 2.0, y + height if up else y)


def stem_define(name, point):
    """Format an SVG point as a LilyPond define: /100, Y inverted."""
    ax = round(point[0] * 0.01, 4)
    ay = round(-point[1] * 0.01, 4)
    return f"#(define {name} '({ax} . {ay}))"


def minim_stem_pair(rects):
    """Check the minim placemarkers found: both or neither.

    Args:
        rects: dict of minim stem id → (x, y, width, height) for the rects found.

    Returns:
        rects, unchanged, when both or neither are present.

    Raises:
        inkex.AbortExtension: naming the missing id when only one is present.
    """
    missing = [sid for sid in MINIM_STEM_IDS if sid not in rects]
    if len(missing) == 1:
        raise inkex.AbortExtension(
            f"Missing minim stem placemarker: {missing[0]}.\n\n"
            f"The minim pair needs both <rect id=\"{MINIM_STEM_IDS[0]}\"> and "
            f"<rect id=\"{MINIM_STEM_IDS[1]}\">: draw the missing one, or delete the other."
        )
    return rects


# The named pairs, (up, down), by place
NAMED_PAIRS = {'side': NAMED_STEM_IDS[0:2], 'middle': NAMED_STEM_IDS[2:4]}

# --stem_places: the named places each choice places ('unnamed' places none)
STEM_PLACES = {'both': ('side', 'middle'), 'side': ('side',),
               'middle': ('middle',), 'unnamed': ()}

UNNAMED_CHOICE = "'One unnamed pair (stem-up, stem-down)'"
UNNAMED_CONTROL = "This file's stem-up and stem-down are"


def check_stem_choice(present, stem_places, unnamed_pair):
    """Stop, before anything changes, on a file whose stems the choice cannot place.

    Args:
        present: the stem ids the file has (named, unnamed and minim).
        stem_places: --stem_places (both, side, middle or unnamed).
        unnamed_pair: --unnamed_pair (ask, side or middle).

    Raises:
        inkex.AbortExtension: naming the rect and the fix.
    """
    named = [sid for sid in NAMED_STEM_IDS if sid in present]
    unnamed = [sid for sid in UNNAMED_STEM_IDS if sid in present]
    minim = [sid for sid in MINIM_STEM_IDS if sid in present]
    places = STEM_PLACES[stem_places]

    if not places:
        if named:
            raise inkex.AbortExtension(
                f"This file has named stems ({', '.join(named)}), and Stems to place "
                f"is {UNNAMED_CHOICE}.\n\n"
                f"Choose a named place under Stems to place, or delete {', '.join(named)}."
            )
        return

    if unnamed and unnamed_pair == 'ask':
        raise inkex.AbortExtension(
            f"This file has the unnamed pair ({', '.join(unnamed)}), and Stems to place "
            f"names the stems it places.\n\n"
            f"Set \"{UNNAMED_CONTROL}\" to Side stems or Middle stems, and the pair takes "
            f"that place's names where it is; or choose {UNNAMED_CHOICE} under Stems to place."
        )

    for place, pair in NAMED_PAIRS.items():
        have = [sid for sid in pair if sid in present]
        if len(have) == 1 and place not in places:
            missing = next(sid for sid in pair if sid not in present)
            raise inkex.AbortExtension(
                f"Missing stem placemarker: {missing}.\n\n"
                f"{have[0]} has no partner, and Stems to place does not place the {place} "
                f"stems. Draw <rect id=\"{missing}\">, delete {have[0]}, or choose a "
                f"Stems to place that includes the {place} stems."
            )

    if minim:
        raise inkex.AbortExtension(
            f"This file has the minim pair ({', '.join(minim)}), and Stems to place "
            f"names its stems.\n\n"
            f"The minim pair goes with the unnamed pair only: delete {', '.join(minim)}, "
            f"or choose {UNNAMED_CHOICE} under Stems to place."
        )


def unnamed_pair_renames(present, stem_places, unnamed_pair):
    """The new ids of the file's stem-up and stem-down, when asked to name them.

    Args:
        present: the stem ids the file has.
        stem_places: --stem_places; the unnamed choice renames nothing.
        unnamed_pair: --unnamed_pair; side or middle names the pair for
            that place, ask renames nothing.

    Returns:
        {old id: new id} for the unnamed stems present, or {} for none.

    Raises:
        inkex.AbortExtension: when the new id is one the file already has.
    """
    if not STEM_PLACES[stem_places] or unnamed_pair not in NAMED_PAIRS:
        return {}
    renames = {old: new for old, new in zip(UNNAMED_STEM_IDS, NAMED_PAIRS[unnamed_pair])
               if old in present}
    for old, new in renames.items():
        if new in present:
            raise inkex.AbortExtension(
                f"This file has both {old} and {new}, so {old} cannot take the name {new}.\n\n"
                f"Delete one of them, or set \"{UNNAMED_CONTROL}\" to the other place."
            )
    return renames


def stem_name_disagreement(sid, rect, left, right):
    """The message for a named stem whose position reads as the other place.

    Args:
        sid: a named stem id.
        rect: its (x, y, width, height).
        left, right: the notehead box's edges.

    Returns:
        The message, or None when its position agrees with its name.
    """
    named = 'side' if sid in NAMED_PAIRS['side'] else 'middle'
    read = stem_place_from_position(rect, left, right)
    if read == named:
        return None
    other = sid.replace(f'-{named}', f'-{read}')
    cx = round((rect[0] + rect[2] / 2.0) * 0.01, 4)
    nearer = ("the notehead's centre line than its edge" if read == 'middle'
              else "the notehead's edge than its centre line")
    return (f"{sid} is named for the {named}, but its centre (x = {cx}) is nearer "
            f"{nearer}: it reads as a {read} stem. Nothing was renamed or moved. "
            f"If it is a {read} stem, give it the id {other}.")


# ═══════════════════════════════════════════════════════════════════════════════
#  The check: does a file hold to format 1 (docs/glyph-svg-format.md)?
# ═══════════════════════════════════════════════════════════════════════════════

SVG = '{http://www.w3.org/2000/svg}'

# How far the viewport and full view may be from the drawing, in SVG units:
# the formatter leaves a drawing within 1 unit of its place, and rounding to
# whole units can add as much again (format page, rule 12)
CHECK_TOLERANCE = 2.0

NUMBER = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'

OBJECT_TO_PATH = "In Inkscape, select it and use Path > Object to Path (Ctrl+Shift+C)."

# Rule 3: what is drawn that is not a path, and the fix for each
NOT_A_PATH = {
    **{tag: OBJECT_TO_PATH for tag in ('text', 'rect', 'circle', 'ellipse', 'line',
                                       'polygon', 'polyline')},
    'use': "In Inkscape, select it and use Edit > Clone > Unlink Clone.",
    'image': "Trace it with Path > Trace Bitmap, or redraw it as paths.",
    'svg': "Move its contents into the drawing (Object > Ungroup).",
    'foreignObject': "Delete it, and redraw what it shows as paths.",
}

SVG_ARGS = {'M': 2, 'L': 2, 'C': 6, 'Z': 0}
SCHEME_COMMANDS = {'moveto': 'M', 'lineto': 'L', 'curveto': 'C', 'closepath': 'Z'}
LILYPOND_ATTRS = ('data-lilypond-notehead', 'data-lilypond-hollow', 'data-lilypond-glyph')

APPLY_AGAIN = "Apply the formatter again"


def _tag(el):
    return el.tag.split('}')[-1]


def _name(el):
    """How a fault names an element: its id, or its tag when it has none."""
    return el.get('id') or f"<{_tag(el)}>"


def _numbers(text, count):
    """text as exactly count finite numbers, or None."""
    try:
        nums = [float(n) for n in re.split(r'[\s,]+', (text or '').strip())]
    except ValueError:
        return None
    return nums if len(nums) == count and all(map(math.isfinite, nums)) else None


def strict_mclz(d):
    """True when d is only absolute M, L, C and Z, each with its own numbers (rule 4)."""
    group = re.compile(rf'([A-Za-z])((?:[\s,]*{NUMBER})*)')
    groups = group.findall(d or '')
    if not groups or group.sub('', d).strip(' \t\r\n,'):
        return False
    return all(cmd in SVG_ARGS and len(re.findall(NUMBER, nums)) == SVG_ARGS[cmd]
               for cmd, nums in groups)


def parse_scheme_path(text):
    """A data-lilypond-* value as [(M|L|C|Z, [numbers])], or None when it is not one."""
    text = (text or '').strip()
    if not (text.startswith("'(") and text.endswith(')')):
        return None
    body = text[2:-1]
    item = re.compile(rf'\s*\((moveto|lineto|curveto|closepath)((?:\s+{NUMBER})*)\s*\)')
    commands, pos = [], 0
    while (m := item.match(body, pos)):
        cmd = SCHEME_COMMANDS[m.group(1)]
        nums = [float(n) for n in re.findall(NUMBER, m.group(2))]
        if len(nums) != SVG_ARGS[cmd]:
            return None
        commands.append((cmd, nums))
        pos = m.end()
    return commands if not body[pos:].strip() else None


def scheme_disagreement(text, commands):
    """How a data-lilypond-* value differs from its path's commands (rule 15), or None.

    The value agrees when it has the same commands, each coordinate the
    path's /100 with Y negated, to the 4 decimals format_scheme writes.
    """
    found = parse_scheme_path(text)
    if found is None:
        return "is not a LilyPond path: '( (moveto x y) (lineto x y) (curveto ...) (closepath))"
    if len(found) != len(commands):
        return f"has {len(found)} commands, and the path has {len(commands)}"
    for i, ((cmd, nums), (want, args)) in enumerate(zip(found, commands), 1):
        expected = [round(a * 0.01, 4) * (-1 if k % 2 else 1) for k, a in enumerate(args)]
        if cmd != want or any(abs(n - e) > 1e-4 + 1e-9 for n, e in zip(nums, expected)):
            return f"disagrees with the path at command {i} ({want} in the path's d)"
    return None


def _commands(path):
    """A path's normalized commands, or None when its d does not parse."""
    try:
        return parse_and_normalize(path.get('d') or '')
    except inkex.AbortExtension:
        return None


def _box(paths):
    """(left, top, right, bottom) of the paths' outlines, or None when none has one."""
    points = [p for path in paths for p in path_extreme_points(_commands(path) or [])]
    if not points:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _near(a, b):
    return abs(a - b) <= CHECK_TOLERANCE + 1e-9


def _height_said(value, top):
    """Rule 7's fault for a data-semitone-height value that is missing or out of range."""
    said = "no data-semitone-height" if value is None else f"data-semitone-height {value!r}"
    return f"has {said}: it needs the height in semitones, a number from 0.5 to {top}."


def check_glyph_svg(root):
    """Check a parsed SVG document against format 1 (docs/glyph-svg-format.md).

    Args:
        root: the document's root element (lxml).

    Returns:
        One line for each fault, '<element>: rule <n>: <fault>. <fix>',
        in the order of the rules; [] when the file holds to format 1.
    """
    faults = []

    def fault(el, rule, text):
        faults.append(f"{_name(el)}: rule {rule}: {text}")

    # Rule 1: an SVG document
    if root.tag != f'{SVG}svg':
        fault(root, 1, f"the root element is <{_tag(root)}>, not <svg> in the SVG namespace. "
                       "Save the drawing as an SVG file.")
        return faults

    # Everything drawn: outside <defs> and the guidelines layer, which no rule governs
    drawn = []

    def walk(el):
        for child in el:
            if not isinstance(child.tag, str) or child.tag == f'{SVG}defs' \
                    or child.get('id') == GUIDELINES_LAYER_ID:
                continue
            drawn.append(child)
            walk(child)
    walk(root)

    def of(tag):
        return [el for el in drawn if el.tag == f'{SVG}{tag}']
    paths = of('path')

    # Rule 2: a notehead file or a glyph file (a second 'notehead' is rule 6's fault)
    notehead = next((p for p in paths if p.get('id') == 'notehead'), None)
    is_notehead = (notehead is not None
                   and not any(p.get('data-semitone-height') is not None
                               for p in paths if p.get('id') != 'notehead')
                   and not any(p.get('data-lilypond-glyph') is not None for p in paths))
    hollow = next((p for p in paths if p.get('id') == 'hollow'), None) if is_notehead else None

    # Rule 3: every shape is a path
    for el in drawn:
        tag = _tag(el)
        if el.tag == f'{SVG}{tag}' and tag in NOT_A_PATH \
                and not (tag == 'rect' and (el.get('id') or '').startswith('stem-')):
            fault(el, 3, f"is a <{tag}>, not a path. {NOT_A_PATH[tag]}")
    if not paths:
        fault(root, 3, "draws nothing: the file has no path. Draw the glyph as a path.")

    # Rule 4: strict M, L, C and Z
    for p in paths:
        if not strict_mclz(p.get('d')):
            fault(p, 4, "has path data that is not only absolute M, L, C and Z. "
                        f"{APPLY_AGAIN}, which rewrites every path that way.")

    # Rule 5: no transform
    for el in paths + of('rect') + of('g'):
        if el.get('transform') is not None:
            fault(el, 5, f"has a transform. {APPLY_AGAIN}, which bakes it into the coordinates.")

    # Rule 6: one notehead, at most one hollow, counted over the whole file
    # (<defs> and the guidelines layer included), keeping the drawn one
    if is_notehead:
        for word in ('notehead', 'hollow'):
            same = [el for el in root.iter() if isinstance(el.tag, str) and el.get('id') == word]
            kept = next((el for el in drawn if el.get('id') == word), None)
            if kept is None and same:
                kept = same[0]
            for el in same:
                if el is not kept:
                    fault(el, 6, f"is a second element with the id '{word}', and a file has "
                                 "one. Give it another id, or delete it.")
        for p in paths:
            for word in ('notehead', 'hollow'):
                eid = p.get('id') or ''
                if word in eid.lower() and eid != word:
                    fault(p, 6, f"has an id that contains '{word}', which only the {word} "
                                f"has. Give it another id.")
        for el in drawn:
            if el.get('id') == 'hollow' and el.tag != f'{SVG}path' and _tag(el) not in NOT_A_PATH:
                fault(el, 6, f"is a <{_tag(el)}>, not a path. {OBJECT_TO_PATH}")

    # Rule 7: data-semitone-height
    height = None
    if is_notehead:
        value = notehead.get('data-semitone-height')
        height = (_numbers(value, 1) or [None])[0]
        if height is None or not 0.5 <= height <= 20:
            height = None
            fault(notehead, 7, f"{_height_said(value, 20)} Apply the Notehead Formatter, which "
                               "writes the height you give it.")
    else:
        first = None
        for p in paths:
            value = p.get('data-semitone-height')
            s = (_numbers(value, 1) or [None])[0]
            if s is None or not 0.5 <= s <= 50:
                fault(p, 7, f"{_height_said(value, 50)} Apply the General Glyph Formatter, "
                            "which writes the height you give it on every path.")
            elif first is None:
                first, height = p, s
            elif s != height:
                fault(p, 7, f"has data-semitone-height {s:g}, and {_name(first)} has {height:g}: "
                            "every path carries the one height. Apply the General Glyph "
                            "Formatter again.")

    # Rule 8: a stem is a <rect> with a known id
    stems = {}   # id -> element, for every known stem id present
    rects = {}   # id -> (x, y, width, height), for every stem rect that reads
    for el in drawn:
        sid = el.get('id') or ''
        if not sid.startswith('stem-'):
            continue
        if sid not in STEM_IDS:
            fault(el, 8, "has an id that begins with stem-, and is not a stem's id "
                         f"({', '.join(NAMED_STEM_IDS + UNNAMED_STEM_IDS + MINIM_STEM_IDS)}). "
                         "Give it another id.")
        elif not is_notehead:
            fault(el, 8, "is a stem, and a glyph file has none. Delete it, or format the "
                         "file with the Notehead Formatter.")
        else:
            stems.setdefault(sid, el)
            box = [(_numbers(el.get(a), 1) or [None])[0] for a in ('x', 'y', 'width', 'height')]
            if el.tag != f'{SVG}rect':
                fault(el, 8, f"is a <{_tag(el)}>, not a rect. Delete it and draw it as a "
                             f"rectangle with the id '{sid}'.")
            elif None in box or box[2] <= 0 or box[3] <= 0:
                fault(el, 8, "needs numbers for x, y, width and height, the width and height "
                             f"greater than 0. Draw it again as a rectangle with the id '{sid}'.")
            else:
                rects[sid] = tuple(box)

    # Rule 9: each pair whole or absent
    for pair in (*NAMED_PAIRS.values(), UNNAMED_STEM_IDS):
        have = [sid for sid in pair if sid in stems]
        if len(have) == 1:
            missing = next(sid for sid in pair if sid not in stems)
            fault(stems[have[0]], 9, f"has no partner. Draw <rect id=\"{missing}\">, or "
                                     f"delete {have[0]}.")

    # Rule 10: named or unnamed, never both
    named = [sid for sid in NAMED_STEM_IDS if sid in stems]
    unnamed = [sid for sid in UNNAMED_STEM_IDS if sid in stems]
    minim = [sid for sid in MINIM_STEM_IDS if sid in stems]
    if named and unnamed:
        fault(stems[unnamed[0]], 10, f"is an unnamed stem, in a file with named stems "
                                     f"({', '.join(named)}). Delete {', '.join(unnamed)}, "
                                     "or delete the named stems.")

    # Rule 11: the minim pair, whole, and never beside named stems
    if len(minim) == 1:
        missing = next(sid for sid in MINIM_STEM_IDS if sid not in stems)
        fault(stems[minim[0]], 11, f"has no partner. Draw <rect id=\"{missing}\">, or "
                                   f"delete {minim[0]}.")
    if named and minim:
        fault(stems[minim[0]], 11, f"is a minim stem, in a file with named stems "
                                   f"({', '.join(named)}): the minim pair goes with the "
                                   f"unnamed pair only. Delete {', '.join(minim)}.")

    # Rule 12: the viewport is the glyph's box
    fix = f"{APPLY_AGAIN}, which fits the viewport to the drawing."
    width = (_numbers(root.get('width'), 1) or [None])[0]
    high = (_numbers(root.get('height'), 1) or [None])[0]
    vb = _numbers(root.get('viewBox'), 4)
    if width is None or high is None or vb is None:
        fault(root, 12, f"needs a plain number for width and height, and four for viewBox "
                        f"(width {root.get('width')!r}, height {root.get('height')!r}, "
                        f"viewBox {root.get('viewBox')!r}). {fix}")
        vb = None
    else:
        w, h = vb[2], vb[3]
        if not (_near(w, width) and _near(h, high) and _near(vb[0], -w / 2) and _near(vb[1], -h / 2)):
            fault(root, 12, f"has viewBox {root.get('viewBox')!r} for width {width:g} and height "
                            f"{high:g}: the viewBox is '-w/2 -h/2 w h', for the width w and "
                            f"height h. {fix}")
        if height is not None and not _near(h, height * 100):
            fault(root, 12, f"has a viewport {h:g} high, and data-semitone-height {height:g} "
                            f"makes it {height * 100:g}. {fix}")
        box = _box([notehead] if is_notehead else paths)
        if box is not None:
            bw, bh = box[2] - box[0], box[3] - box[1]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if not (_near(cx, 0) and _near(cy, 0) and _near(bw, w) and _near(bh, h)):
                what = 'notehead' if is_notehead else 'glyph'
                fault(root, 12, f"has a viewport {w:g} x {h:g}, and the {what} is {bw:g} x "
                                f"{bh:g} centred on ({cx:g}, {cy:g}): the viewport is the "
                                f"{what}'s box, centred on (0, 0). {fix}")

    # Rule 13: the full view holds the viewport and every stem rect
    view = next((el for el in root if el.tag == f'{SVG}view' and el.get('id') == FULL_VIEW_ID), None)
    if view is None:
        fault(root, 13, f"has no <view id=\"{FULL_VIEW_ID}\">. {APPLY_AGAIN}, which writes it.")
    elif vb is not None:
        boxes = [(vb[0], vb[1], vb[2], vb[3])] + list(rects.values())
        left = min(b[0] for b in boxes)
        top = min(b[1] for b in boxes)
        want = (left, top, max(b[0] + b[2] for b in boxes) - left,
                max(b[1] + b[3] for b in boxes) - top)
        got = _numbers(view.get('viewBox'), 4)
        if got is None or not all(map(_near, got, want)):
            fault(view, 13, f"has viewBox {view.get('viewBox')!r}, and the box holding the "
                            f"viewport and every stem is '{' '.join(f'{v:g}' for v in want)}'. "
                            f"{APPLY_AGAIN}, which writes it.")

    # Rule 14: LilyPond data, all or none, each on its own path
    if is_notehead:
        targets = [(notehead, 'data-lilypond-notehead')]
        if hollow is not None:
            targets.append((hollow, 'data-lilypond-hollow'))
    else:
        targets = [(p, 'data-lilypond-glyph') for p in paths]
    carrying = [(el, attr) for el, attr in targets if el.get(attr) is not None]
    if carrying:
        for el, attr in targets:
            if el.get(attr) is None:
                fault(el, 14, f"has no {attr}, and {_name(carrying[0][0])} has "
                              f"{carrying[0][1]}: every path has its LilyPond data, or none "
                              f"does. {APPLY_AGAIN}, with Include LilyPond path data ticked "
                              "or unticked.")
    kind = 'notehead' if is_notehead else 'glyph'
    for el in drawn:
        for attr in LILYPOND_ATTRS:
            if el.get(attr) is not None and not any(t is el and a == attr for t, a in targets):
                fault(el, 14, f"carries {attr}, which a {kind} file does not give it. "
                              f"{APPLY_AGAIN}, which writes only the file's own.")

    # Rule 15: each value is its path
    for el, attr in carrying:
        commands = _commands(el)
        reason = commands is not None and scheme_disagreement(el.get(attr), commands)
        if reason:
            fault(el, 15, f"{attr} {reason}. {APPLY_AGAIN}, which writes it from the path.")

    return faults


def check_file(path):
    """check_glyph_svg on the file at path; a file that is not XML is a rule 1 fault."""
    parser = inkex.etree.XMLParser(resolve_entities=False, no_network=True)
    try:
        root = inkex.etree.parse(os.fspath(path), parser).getroot()
    except (OSError, inkex.etree.XMLSyntaxError) as err:
        return [f"{path}: rule 1: cannot be read as XML ({err}). Save the drawing as an SVG file."]
    return check_glyph_svg(root)


def check_main(args):
    """The --check command: print each fault of one file, and return the exit code.

    Args:
        args: the arguments after --check: one SVG file.

    Returns:
        0 when the file holds to format 1, 1 when it has a fault, 2 for a wrong call.
    """
    if len(args) != 1:
        print("usage: python music_glyph_toolkit.py --check <file.svg>", file=sys.stderr)
        return 2
    faults = check_file(args[0])
    for line in faults:
        print(line)
    return 1 if faults else 0


# ═══════════════════════════════════════════════════════════════════════════════
#  Inkscape extension class
# ═══════════════════════════════════════════════════════════════════════════════

def parse_semitones(value, label, min_val, max_val):
    """Parse a semitone height string to float with range validation.

    Args:
        value: String from the INX text field.
        label: Human-readable field name for error messages.
        min_val: Minimum allowed value (inclusive).
        max_val: Maximum allowed value (inclusive).

    Returns:
        float: The parsed value.

    Raises:
        inkex.AbortExtension: If the value is not a valid number or is out of range.
    """
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise inkex.AbortExtension(
            f"{label}: '{value}' is not a valid number. Please enter a numeric value (e.g. 2.0, 2.72, 1.5)."
        )
    if result < min_val or result > max_val:
        raise inkex.AbortExtension(
            f"{label}: {result} is out of range. Please enter a value between {min_val} and {max_val}."
        )
    return result


class MusicGlyphToolkit(inkex.EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument("--active_tab", type=str, default="tab_notehead")
        pars.add_argument("--nh_semitones", type=str, default="2.0")
        pars.add_argument("--stem_placemarkers", type=inkex.Boolean, default=True)
        pars.add_argument("--stem_places", type=str, default="both", choices=sorted(STEM_PLACES))
        pars.add_argument("--unnamed_pair", type=str, default="ask", choices=["ask", "side", "middle"])
        pars.add_argument("--color_stem_up", type=str, default="#FF00FF")
        pars.add_argument("--color_stem_down", type=str, default="#00FFFF")
        pars.add_argument("--glyph_semitones", type=str, default="4.0")
        pars.add_argument("--round_decimals", type=int, default=3)
        pars.add_argument("--show_guidelines", type=inkex.Boolean, default=True)
        pars.add_argument("--include_lilypond_data", type=inkex.Boolean, default=True)
        pars.add_argument("--export_lilypond", type=inkex.Boolean, default=False)
        pars.add_argument("--lilypond_path", type=str, default="")

    def effect(self):
        # One action: always format the canvas (safe to repeat), then, when
        # asked, export the .ly from the document just formatted
        tab = self.options.active_tab

        if tab == "tab_notehead":
            self.process_notehead()
        elif tab == "tab_glyph":
            self.process_glyph()

        # Embed pre-baked LilyPond path data after normalization, removing
        # first whatever an earlier run left, in this mode or the other
        self._strip_lilypond_data()
        if self.options.include_lilypond_data:
            self._embed_lilypond_data(tab)

        if self.options.export_lilypond:
            self.export_lilypond(stems=(tab == "tab_notehead"))

    SVG_NS = '{http://www.w3.org/2000/svg}'
    INKSCAPE_NS = '{http://www.inkscape.org/namespaces/inkscape}'

    def _collect_glyph_colors(self):
        """Extract all fill/stroke colors from notehead, hollow, and stem elements."""
        colors = []
        for elem in self.svg.descendants():
            eid = elem.get('id', '')
            if eid in ('notehead', 'hollow') or eid in STEM_IDS:
                style = elem.get('style', '')
                colors.extend(parse_hex_color(style))
                # Also check direct fill/stroke attributes
                for attr in ('fill', 'stroke'):
                    val = elem.get(attr, '')
                    colors.extend(parse_hex_color(val))
        return colors

    @staticmethod
    def _semitone_label_and_id(offset):
        """Generate the label and element ID for a semitone at the given offset.
        
        Convention:
            offset  0 → "semitone i"
            offset +3 → "semitone i + 3"
            offset -2 → "semitone i - 2"
        """
        if offset == 0:
            return "semitone i", "guideline-semi-i"
        elif offset > 0:
            return f"semitone i + {offset}", f"guideline-semi-iplus{offset}"
        else:
            return f"semitone i - {abs(offset)}", f"guideline-semi-iminus{abs(offset)}"

    def generate_guidelines(self, tnw, tnh, y_min, y_max, show=True):
        """Create semitone reference lines in a dedicated Inkscape layer.
        
        Generates enough guideline pairs to cover the full vertical extent
        of all visible elements (including stems). Each semitone is marked
        by a pair of abutting dashed lines whose colors are dynamically
        chosen to contrast against the notehead, hollow, and stem colors.
        
        Args:
            tnw: Target width in SVG units (viewport width).
            tnh: Target height in SVG units (viewport height).
            y_min: Topmost SVG Y coordinate of all visible elements (most negative).
            y_max: Bottommost SVG Y coordinate of all visible elements (most positive).
            show: If True the guidelines layer is visible; if False, hidden.
        """
        svg = self.svg
        SUPS = 100.0  # SVG units per semitone
        
        # Compute the range of semitone offsets needed to cover y_min to y_max.
        # SVG Y-down: semitone at offset N is at SVG y = -(N * SUPS).
        # So offset = -y / SUPS. We need offsets from floor(-y_max/SUPS) to ceil(-y_min/SUPS).
        offset_min = math.floor(-y_max / SUPS)
        offset_max = math.ceil(-y_min / SUPS)
        
        # Reuse the guidelines layer, replacing only the lines generated into
        # it, so anything else the user put there survives the re-run
        guidelines_layer = svg.getElementById(GUIDELINES_LAYER_ID)
        if guidelines_layer is None:
            guidelines_layer = inkex.etree.SubElement(svg, f'{self.SVG_NS}g', attrib={
                'id': GUIDELINES_LAYER_ID,
                f'{self.INKSCAPE_NS}groupmode': 'layer',
                f'{self.INKSCAPE_NS}label': 'Semitone Guidelines',
            })
        for child in list(guidelines_layer):
            if child.get('id', '').startswith('guideline-semi-'):
                guidelines_layer.remove(child)
        guidelines_layer.set('style', f'display:{"inline" if show else "none"}')

        # Pick guideline colors that contrast against existing glyph colors
        existing_colors = self._collect_glyph_colors()
        color_a, color_b = pick_guideline_colors(existing_colors)
        
        # Shared line properties
        stroke_w = 1.0
        half_stroke = stroke_w / 2.0
        dash = '6,4'
        half_w = tnw / 2.0
        
        for offset in range(offset_min, offset_max + 1):
            label, guide_id = self._semitone_label_and_id(offset)
            
            # SVG Y-down: higher pitch = more negative Y
            y = -(offset * SUPS)
            
            # Group for this semitone pair
            pair_group = inkex.etree.SubElement(guidelines_layer, f'{self.SVG_NS}g', attrib={
                'id': guide_id,
                f'{self.INKSCAPE_NS}label': label,
            })
            
            # Upper line (color A) just above the semitone Y (inner edge touches y)
            inkex.etree.SubElement(pair_group, f'{self.SVG_NS}line', attrib={
                'id': f'{guide_id}-upper',
                'x1': str(-half_w), 'y1': str(y - half_stroke),
                'x2': str(half_w),  'y2': str(y - half_stroke),
                'style': f'stroke:{color_a};stroke-width:{stroke_w};stroke-dasharray:{dash};stroke-opacity:0.8',
            })
            
            # Lower line (color B) just below the semitone Y (inner edge touches y)
            inkex.etree.SubElement(pair_group, f'{self.SVG_NS}line', attrib={
                'id': f'{guide_id}-lower',
                'x1': str(-half_w), 'y1': str(y + half_stroke),
                'x2': str(half_w),  'y2': str(y + half_stroke),
                'style': f'stroke:{color_b};stroke-width:{stroke_w};stroke-dasharray:{dash};stroke-opacity:0.8',
            })

    def generate_full_view(self, tnw, tnh, rects):
        """Create or update a <view> element whose viewBox encompasses all objects
        including stems, so a consuming program can optionally show everything.

        Args:
            tnw: Target notehead/glyph width in SVG units.
            tnh: Target notehead/glyph height in SVG units.
            rects: list of (x, y, width, height) stem placemarker rects to
                   include, empty if no stems (glyph mode).
        """
        svg = self.svg
        DEC_PLACES = self.options.round_decimals
        
        # Remove existing <view> if present
        for elem in svg:
            if elem.get('id') == FULL_VIEW_ID:
                svg.remove(elem)
                break
        
        # Extent of the glyph box united with every stem rect
        x_left = min([-tnw / 2.0] + [x for x, y, w, h in rects])
        x_right = max([tnw / 2.0] + [x + w for x, y, w, h in rects])
        y_top = min([-tnh / 2.0] + [y for x, y, w, h in rects])
        y_bottom = max([tnh / 2.0] + [y + h for x, y, w, h in rects])
        
        full_w = x_right - x_left
        full_h = y_bottom - y_top
        
        vb = (f"{round(x_left, DEC_PLACES)} {round(y_top, DEC_PLACES)} "
              f"{round(full_w, DEC_PLACES)} {round(full_h, DEC_PLACES)}")
        
        inkex.etree.SubElement(svg, f'{self.SVG_NS}view', attrib={
            'id': FULL_VIEW_ID,
            'viewBox': vb,
        })

    def _bake_transforms(self):
        """Bake every transform on or above a path or stem rect into its geometry.

        Must run before any bounding box calculations or processing.

        Each group's or layer's transform is pushed down onto its children
        and cleared, outermost first, so no transform is left above a shape.
        Each non-stem path is then normalized to cubic Béziers and its own
        transform applied: inkex.apply_transform() cannot carry elliptical
        arc parameters through a rotation or skew, but cubics transform
        correctly under any affine map, and inkex measures chained S
        commands wrongly. Each transformed stem rect, such as Inkscape's
        flip (negated x, scale(-1,1)), becomes its transformed bounding box.
        """
        for group in self.svg.descendants().filter(inkex.Group):
            if group.get('transform') is None:
                continue
            for child in group:
                if isinstance(child, inkex.ShapeElement):
                    child.transform = group.transform @ child.transform
            del group.attrib['transform']

        for elem in self.svg.descendants().filter(PathElement):
            if elem.get('id', '') in STEM_IDS:
                continue
            commands = parse_and_normalize(elem.get('d', ''))
            elem.set('d', format_svg_d(commands, decimals=6))
            elem.apply_transform()

        for elem in self.svg.descendants().filter(inkex.Rectangle):
            if elem.get('id') not in STEM_IDS or elem.get('transform') is None:
                continue
            box = elem.bounding_box()
            for attr, value in (('x', box.left), ('y', box.top),
                                ('width', box.width), ('height', box.height)):
                elem.set(attr, str(value))
            del elem.attrib['transform']

    def _normalize_paths(self):
        """Rewrite every non-stem path as strict M/C/L/Z, rounded to the chosen
        decimals: the export accepts nothing else (stem rects are not paths).

        The formatters call it before they measure, so a first run measures
        the same rounded geometry that a re-run would.
        """
        for elem in self.svg.descendants().filter(PathElement):
            if elem.get('id', '') not in STEM_IDS:
                commands = parse_and_normalize(elem.get('d'))
                elem.set('d', format_svg_d(commands, self.options.round_decimals))

    def _notehead_layer(self, notehead):
        """The notehead's own layer: its nearest layer ancestor outside the
        guidelines layer, or the document root when it has none."""
        ancestors = list(notehead.iterancestors())
        ids = [a.get('id') for a in ancestors]
        if GUIDELINES_LAYER_ID in ids:
            ancestors = ancestors[ids.index(GUIDELINES_LAYER_ID) + 1:]
        return next((a for a in ancestors
                     if a.get(f'{self.INKSCAPE_NS}groupmode') == 'layer'), self.svg)

    def _find_existing_stem(self, stem_id):
        """Find an existing stem element (rect or path) by ID."""
        for elem in self.svg.descendants():
            if elem.get('id') == stem_id:
                return elem
        return None

    def _move_stem_rects(self, dx, dy, scale):
        """Translate by (dx, dy), then scale about the origin, every stem rect,
        as the paths are, so the stems keep their place relative to the notehead."""
        for elem in self.svg.descendants():
            if elem.get('id') in STEM_IDS and isinstance(elem, inkex.Rectangle):
                x, y, w, h = (float(elem.get(a, '0')) for a in ('x', 'y', 'width', 'height'))
                elem.set('x', str((x + dx) * scale))
                elem.set('y', str((y + dy) * scale))
                elem.set('width', str(w * scale))
                elem.set('height', str(h * scale))

    def _read_rects(self, ids):
        """Return {id: (x, y, width, height)} for the elements whose id is in ids.

        Raises:
            inkex.AbortExtension: when one of them is not a <rect>.
        """
        rects = {}
        for elem in self.svg.descendants():
            eid = elem.get('id')
            if eid not in ids:
                continue
            if not isinstance(elem, inkex.Rectangle):
                raise inkex.AbortExtension(
                    f"The stem placemarker '{eid}' is a <{elem.TAG.split('}')[-1]}>, not a rectangle.\n\n"
                    f"Delete it and draw it as a rectangle with the id '{eid}'."
                )
            rects[eid] = tuple(float(elem.get(a, '0')) for a in ('x', 'y', 'width', 'height'))
        return rects

    def _embed_lilypond_data(self, tab):
        """Embed pre-baked LilyPond path data as data- attributes on SVG elements.

        Called after MCLZ normalization to ensure paths are fully normalized.
        The attribute value is the complete LilyPond path string in wrapped
        format: '((moveto x y) (curveto ...) ... (closepath))

        In notehead mode: sets data-lilypond-notehead on #notehead,
                          data-lilypond-hollow on #hollow (if present).
        In glyph mode:    sets data-lilypond-glyph on each non-stem path element.
        """
        if tab == "tab_notehead":
            for elem in self.svg.descendants().filter(PathElement):
                eid = elem.get('id', '')
                if eid == 'notehead':
                    commands = parse_and_normalize(elem.get('d', ''))
                    scheme = format_scheme(commands)
                    elem.set('data-lilypond-notehead', f"'(\n{scheme})")
                elif eid == 'hollow':
                    commands = parse_and_normalize(elem.get('d', ''))
                    scheme = format_scheme(commands)
                    elem.set('data-lilypond-hollow', f"'(\n{scheme})")

        elif tab == "tab_glyph":
            for elem in self.svg.descendants().filter(PathElement):
                eid = elem.get('id', '')
                if eid in STEM_IDS:
                    continue
                commands = parse_and_normalize(elem.get('d', ''))
                scheme = format_scheme(commands)
                elem.set('data-lilypond-glyph', f"'(\n{scheme})")

    def _strip_lilypond_data(self):
        """Remove any data-lilypond-* attributes from all elements.

        Called on every Update before embedding, so attributes from previous
        runs (including a run in the other mode) never survive.
        """
        lilypond_attrs = ('data-lilypond-notehead', 'data-lilypond-hollow', 'data-lilypond-glyph')
        for elem in self.svg.descendants().filter(PathElement):
            for attr in lilypond_attrs:
                if elem.get(attr) is not None:
                    del elem.attrib[attr]

    def process_notehead(self):
        svg = self.svg
        
        # --- BAKE PRE-EXISTING TRANSFORMS ---
        # Normalize arcs to cubics, then apply any transforms (flips,
        # rotations, etc.) into path data before processing.
        self._bake_transforms()
        
        # --- SAFETY CHECK ---
        # Check for unconverted objects that should be paths
        # (exclude rect elements with stem IDs — those are our managed stems)
        for elem in svg.descendants():
            eid = elem.get('id', '')
            if eid and ('notehead' in eid.lower() or 'hollow' in eid.lower()):
                if not isinstance(elem, inkex.PathElement):
                    # Before raising, check if this non-path element (e.g. a <g>
                    # group) contains a descendant PathElement with the same
                    # keyword.  If so, silently skip — the path will be found
                    # later by the filter(PathElement) lookup.
                    keyword = 'notehead' if 'notehead' in eid.lower() else 'hollow'
                    has_descendant_path = False
                    if hasattr(elem, 'descendants'):
                        for child in elem.descendants():
                            if isinstance(child, inkex.PathElement) and \
                               keyword in child.get('id', '').lower():
                                has_descendant_path = True
                                break
                    if has_descendant_path:
                        continue
                    tag_name = elem.TAG.split('}')[-1]
                    raise inkex.AbortExtension(
                        f"Wait! The object '{eid}' is a <{tag_name}>, not a Path.\n\n"
                        "Please select it and press Ctrl+Shift+C (Path > Object to Path) before running this tool."
                    )
        
        S = parse_semitones(self.options.nh_semitones, "Notehead Height", 0.5, 20.0)
        TARGET_HEIGHT = S * 100.0
        
        noteheads = [e for e in svg.descendants().filter(PathElement) if 'notehead' in e.get('id', '').lower()]
        hollows = [e for e in svg.descendants().filter(PathElement) if 'hollow' in e.get('id', '').lower()]

        # Find existing stems (could be rect or path from previous runs)
        placed_ids = NAMED_STEM_IDS + UNNAMED_STEM_IDS
        existing_stems = {sid: self._find_existing_stem(sid) for sid in placed_ids}
        if self.options.stem_placemarkers:
            # Name the unnamed pair when asked, then check the stems as named
            present = {sid for sid, elem in existing_stems.items() if elem is not None}
            present |= {sid for sid in MINIM_STEM_IDS if self._find_existing_stem(sid) is not None}
            renames = unnamed_pair_renames(present, self.options.stem_places,
                                           self.options.unnamed_pair)
            present = (present - set(renames)) | set(renames.values())
            check_stem_choice(present, self.options.stem_places, self.options.unnamed_pair)
            for old, new in renames.items():
                existing_stems[old].set('id', new)
                existing_stems[new], existing_stems[old] = existing_stems[old], None

        if len(noteheads) != 1: raise inkex.AbortExtension("Exactly 1 'notehead' path is required.")
        notehead = noteheads[0]
        hollow = hollows[0] if len(hollows) > 0 else None
        layer = self._notehead_layer(notehead)

        notehead.set('id', 'notehead')
        # Only the notehead carries the height here; a glyph-mode run set it on every path
        for elem in svg.descendants().filter(PathElement):
            elem.attrib.pop('data-semitone-height', None)
        notehead.set('data-semitone-height', str(S))
        if hollow is not None:
            hollow.set('id', 'hollow')

        # --- Center and scale path elements only (not stem rects) ---
        # Skip if already processed (idempotent re-runs)
        path_elements = [e for e in svg.descendants().filter(PathElement)]
        
        bbox = notehead.bounding_box()
        already_centered = abs(bbox.center.x) < 1.0 and abs(bbox.center.y) < 1.0
        already_scaled = abs(bbox.height - TARGET_HEIGHT) < 1.0
        
        if not (already_centered and already_scaled):
            cx, cy = bbox.center.x, bbox.center.y
            for elem in path_elements:
                elem.transform.add_translate(-cx, -cy)
                elem.apply_transform()

            bbox = notehead.bounding_box()
            scale_factor = TARGET_HEIGHT / bbox.height
            for elem in path_elements:
                elem.transform.add_scale(scale_factor)
                elem.apply_transform()
            self._move_stem_rects(-cx, -cy, scale_factor)

        # Measure the rounded paths, as a re-run will, so re-runs change nothing
        self._normalize_paths()
        bbox = notehead.bounding_box()

        # --- Set viewport to exact notehead dimensions ---
        # Do this early so Inkscape knows the document size before we add guides
        DEC_PLACES = self.options.round_decimals
        nw = bbox.width
        nh = bbox.height
        nwh = nw / nh  # width-to-height ratio
        tnh = TARGET_HEIGHT  # target SVG notehead height
        tnw = tnh * nwh      # target SVG notehead width
        
        vbMinX = round(-0.5 * tnw, DEC_PLACES)
        vbMinY = round(-0.5 * tnh, DEC_PLACES)
        
        svg.set('width', f"{round(tnw, DEC_PLACES)}")
        svg.set('height', f"{round(tnh, DEC_PLACES)}")
        svg.set('viewBox', f"{vbMinX:.{DEC_PLACES}f} {vbMinY:.{DEC_PLACES}f} {round(tnw, DEC_PLACES):.{DEC_PLACES}f} {round(tnh, DEC_PLACES):.{DEC_PLACES}f}")

        # --- Compute stem attachment points ---
        # Use true geometric extremes (including curve apexes) rather than
        # just path command endpoints, so stems attach at the actual widest
        # points of curved shapes like rounded diamonds and ovals.
        d_str = notehead.get('d', '')
        nh_commands = parse_and_normalize(d_str)
        points = path_extreme_points(nh_commands)

        maxX = max(p[0] for p in points)
        right_points = [p[1] for p in points if abs(p[0] - maxX) < 0.1]
        minY_at_maxX = min(right_points) if right_points else bbox.top

        minX = min(p[0] for p in points)
        left_points = [p[1] for p in points if abs(p[0] - minX) < 0.1]
        maxY_at_minX = max(left_points) if left_points else bbox.bottom

        w_stem = max(TARGET_HEIGHT / 9.0, 100.0 / 5.0)

        # --- Keep the user's stems; drop them without placemarkers. A stem
        # that is not a rect stops the run when the rects are read below ---
        stems = {}
        for sid, elem in existing_stems.items():
            if self.options.stem_placemarkers and elem is not None:
                stems[sid] = elem
            elif elem is not None:
                elem.getparent().remove(elem)

        # Clean up stale data-stem-* attributes from prior extension versions
        for attr in ('data-stem-up-x', 'data-stem-up-y',
                     'data-stem-down-x', 'data-stem-down-y'):
            if notehead.get(attr) is not None:
                del notehead.attrib[attr]

        # --- User-drawn minim stem rects move with the notehead and count in the bounds ---
        rects = list(minim_stem_pair(self._read_rects(MINIM_STEM_IDS)).values())

        if self.options.stem_placemarkers:
            # --- Generate the missing stems as rectangles ---
            # of the places chosen: side stems where stem-up and stem-down
            # have always gone, middle stems centred on x = 0, their ends on
            # the outline across their width (or on the box's top and bottom)
            SVG_NS = '{http://www.w3.org/2000/svg}'
            up, down = self.options.color_stem_up, self.options.color_stem_down
            side_up = (maxX - w_stem, minY_at_maxX - STEM_HEIGHT, up)
            side_down = (minX, maxY_at_minX, down)
            places = STEM_PLACES[self.options.stem_places]
            if places:
                computed = {}
                if 'side' in places:
                    computed.update(zip(NAMED_PAIRS['side'], (side_up, side_down)))
                if 'middle' in places:
                    ends = middle_stem_ends(nh_commands, w_stem / 2.0) or (bbox.top, bbox.bottom)
                    computed.update(zip(NAMED_PAIRS['middle'], (
                        (-w_stem / 2.0, ends[0] - STEM_HEIGHT, up),
                        (-w_stem / 2.0, ends[1], down))))
            else:
                computed = dict(zip(UNNAMED_STEM_IDS, (side_up, side_down)))
            for sid, (x, y, color) in computed.items():
                if sid not in stems:
                    stems[sid] = inkex.etree.SubElement(layer, f'{SVG_NS}rect', attrib={
                        'id': sid,
                        'x': str(x), 'y': str(y),
                        'width': str(w_stem), 'height': str(STEM_HEIGHT),
                        'style': f'fill:{color};stroke:none',
                    })

            placed = self._read_rects(placed_ids)
            rects += list(placed.values())

            # Say where a stem's name and its position disagree; change nothing
            for sid in NAMED_STEM_IDS:
                if sid in placed:
                    message = stem_name_disagreement(sid, placed[sid], -tnw / 2.0, tnw / 2.0)
                    if message:
                        self.msg(message)

        # Gather into the notehead's layer, stems behind notehead/hollow:
        # each pair down then up, named pairs before the unnamed one
        gathered = [g for i in range(0, len(placed_ids), 2)
                    for g in (stems.get(placed_ids[i + 1]), stems.get(placed_ids[i]))]
        for el in gathered + [notehead, hollow]:
            if el is not None:
                layer.append(el)

        # --- Semitone guidelines and full view: notehead bbox + every stem rect ---
        # (notehead only for stemless noteheads such as semibreves / breves)
        all_y_min = min([-tnh / 2.0] + [y for x, y, w, h in rects])
        all_y_max = max([tnh / 2.0] + [y + h for x, y, w, h in rects])
        self.generate_guidelines(tnw, tnh, all_y_min, all_y_max,
                                 show=self.options.show_guidelines)
        self.generate_full_view(tnw, tnh, rects)

    def process_glyph(self):
        svg = self.svg
        
        # --- BAKE PRE-EXISTING TRANSFORMS ---
        # Normalize arcs to cubics, then apply any transforms (flips,
        # rotations, etc.) into path data before processing.
        self._bake_transforms()

        # Stems belong to notehead mode: remove any a notehead-mode run left
        for elem in [e for e in svg.descendants() if e.get('id') in STEM_IDS]:
            elem.getparent().remove(elem)

        # --- SAFETY CHECK ---
        # Allow rect elements with stem IDs, line/g elements from guidelines layer,
        # and view elements — block everything else that isn't a path
        unconverted = []
        for e in svg.descendants():
            eid = e.get('id', '')
            tag = e.TAG.split('}')[-1]
            # Skip elements managed by the toolkit
            if eid in MANAGED_IDS or eid.startswith('guideline-semi-'):
                continue
            # Skip elements inside the guidelines layer
            parent = e.getparent()
            if parent is not None and parent.get('id') == GUIDELINES_LAYER_ID:
                continue
            if tag in ('text', 'circle', 'ellipse', 'polygon', 'polyline'):
                unconverted.append(e)
            elif tag == 'rect' and eid not in STEM_IDS:
                unconverted.append(e)
        if unconverted:
            raise inkex.AbortExtension(
                "Found unconverted text or basic shapes on the canvas.\n\n"
                "Please select all objects (Ctrl+A) and press Ctrl+Shift+C (Path > Object to Path), "
                "and ensure they are unioned (Ctrl++) before running this tool."
            )
            
        S = parse_semitones(self.options.glyph_semitones, "Target Height", 0.5, 50.0)
        TARGET_HEIGHT = S * 100.0
        
        all_paths = list(svg.descendants().filter(PathElement))
        if not all_paths: raise inkex.AbortExtension("No paths found.")
            
        collective_bbox = None
        for path in all_paths:
            pb = path.bounding_box()
            if pb is not None:
                if collective_bbox is None: collective_bbox = pb
                else: collective_bbox += pb
                
        if collective_bbox is None: raise inkex.AbortExtension("Could not calculate bounding box.")
        
        cx, cy = collective_bbox.center.x, collective_bbox.center.y
        for path in all_paths:
            path.transform.add_translate(-cx, -cy)
            path.apply_transform()
            
        scale_factor = TARGET_HEIGHT / collective_bbox.height
        for path in all_paths:
            path.transform.add_scale(scale_factor)
            path.apply_transform()
            path.set('data-semitone-height', str(S))

        # Measure the rounded paths, as a re-run will, so re-runs change nothing
        self._normalize_paths()
        collective_bbox = None
        for path in all_paths:
            pb = path.bounding_box()
            if pb is not None:
                collective_bbox = pb if collective_bbox is None else collective_bbox + pb

        # --- Set viewport to exact glyph dimensions ---
        DEC_PLACES = self.options.round_decimals
        nw = collective_bbox.width
        nh = collective_bbox.height
        nwh = nw / nh  # width-to-height ratio
        tnh = TARGET_HEIGHT
        tnw = tnh * nwh
        
        vbMinX = round(-0.5 * tnw, DEC_PLACES)
        vbMinY = round(-0.5 * tnh, DEC_PLACES)
        
        svg.set('width', f"{round(tnw, DEC_PLACES)}")
        svg.set('height', f"{round(tnh, DEC_PLACES)}")
        svg.set('viewBox', f"{vbMinX:.{DEC_PLACES}f} {vbMinY:.{DEC_PLACES}f} {round(tnw, DEC_PLACES):.{DEC_PLACES}f} {round(tnh, DEC_PLACES):.{DEC_PLACES}f}")
        
        # --- Semitone guidelines as SVG lines in a toggleable layer ---
        # Glyph mode: no stems, extent is just the glyph bbox
        self.generate_guidelines(tnw, tnh, -tnh / 2.0, tnh / 2.0,
                                 show=self.options.show_guidelines)
        
        # --- Full view (no stems in glyph mode) ---
        self.generate_full_view(tnw, tnh, rects=[])

    def export_lilypond(self, stems):
        """Write the formatted document's paths as LilyPond Scheme definitions.

        Runs after an Update, on the document it has just formatted, and
        writes to --lilypond_path, or <name>.ly on the Desktop (or in the
        home folder) when that is blank. Any failure aborts the whole run,
        so Inkscape keeps the canvas as it was.

        Args:
            stems: write the stem attachment defines (notehead mode).

        Produces:
            - \\version header for LilyPond compilation
            - Scheme path defines for each non-stem path element
            - Stem attachment point defines (computed from stem rect geometry,
              scaled to semitone units (÷100) with Y-axis inversion)
        """
        doc_name = self.svg.get('sodipodi:docname', 'music-glyph.svg')
        base_name = os.path.splitext(doc_name)[0]
        clean_base = re.sub(r'[^a-zA-Z0-9-]', '-', base_name).strip('-') or 'music-glyph'
        # A newline in the name would end the comment and start LilyPond code
        comment_name = ''.join(c for c in doc_name if c.isprintable())

        out_lines = [
            '\\version "2.24.2"',
            "",
            f"%% Generated from: {comment_name}",
            "%% Coordinates: semitone units (/100: 1 semitone = 1.0), Y-axis inverted for LilyPond.",
            "%% Usage: (make-path-stencil (concatenate <name>-path) thickness x-scale y-scale fill)",
            ""
        ]

        # Track notehead for stem attachment export
        notehead_elem = None

        for elem in self.svg.descendants().filter(PathElement):
            eid = elem.get('id', 'path')
            if eid in STEM_IDS:
                continue
            
            if 'notehead' in eid.lower():
                notehead_elem = elem
                
            clean_id = re.sub(r'[^a-zA-Z0-9-]', '-', eid).strip('-')
            var_name = f"{clean_base}-{clean_id}-path"

            d_str = elem.get('d')
            commands = parse_and_normalize(d_str)
            scheme_code = format_scheme(commands)

            out_lines.append(f"#(define {var_name} '(")
            out_lines.append(scheme_code)
            out_lines.append("))")
            out_lines.append("")

        # Stem attachment point defines (computed from stem rects): notehead
        # mode only, with placemarkers on. The Update that has just run made
        # both stems and checked the minim pair, so there is nothing to check.
        if stems and notehead_elem is not None and self.options.stem_placemarkers:
            clean_id = re.sub(r'[^a-zA-Z0-9-]', '-', notehead_elem.get('id')).strip('-')
            stem_rects = self._read_rects(STEM_IDS)
            # Attachment points where each stem meets the notehead: side up,
            # side down, middle up, middle down, then the unnamed pair and
            # the minim pair (if drawn) beside it
            for sid in NAMED_STEM_IDS + UNNAMED_STEM_IDS + MINIM_STEM_IDS:
                if sid in stem_rects:
                    point = stem_attachment_point(*stem_rects[sid], up='-up' in sid)
                    out_lines.append(stem_define(f"{clean_base}-{clean_id}-{sid}", point))
            out_lines.append("")

        out_path = self.options.lilypond_path.strip()
        if not out_path:
            out_dir = os.path.join(os.path.expanduser("~"), "Desktop")
            if not os.path.isdir(out_dir):
                out_dir = os.path.expanduser("~")
            out_path = os.path.join(out_dir, f"{clean_base}.ly")
        # Encode before opening, so a failure here writes no file
        data = "\n".join(out_lines).encode('utf-8')
        try:
            with open(out_path, 'wb') as f:
                f.write(data)
        except OSError:
            # A write that fails after the open leaves no empty or partial file
            if os.path.exists(out_path):
                os.remove(out_path)
            raise

        # A message, not an abort: Inkscape keeps the Update that came first
        self.msg(f"LilyPond file saved to:\n{out_path}")


if __name__ == '__main__':
    # The check reads a file and writes none; anything else runs the extension
    if sys.argv[1:2] == ['--check']:
        sys.exit(check_main(sys.argv[2:]))
    MusicGlyphToolkit().run()
