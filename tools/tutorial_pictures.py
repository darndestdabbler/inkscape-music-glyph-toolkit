"""Make the tutorial's pictures of the shapes from the files in examples/.

For each example it writes two SVG files to docs/images/tutorial/:

  <example>-before.svg  the drawing as Inkscape saved it, on its page
  <example>-after.svg   the formatted file, shown at its full-view, so the
                        stems show as well as the notehead

Both get a white background, so they read the same on a dark page.
tools/test_tutorial_pictures.py makes them again and compares them with the
files here, so a change to an example fails until this is run again.

RUN (from the repository root):
  python tools/tutorial_pictures.py
"""
import os
import sys

from lxml import etree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")
PICTURES = os.path.join(ROOT, "docs", "images", "tutorial")
NAMES = ["solid-notehead", "hollow-notehead", "clef"]

SVG = "{http://www.w3.org/2000/svg}"
BEFORE_SCALE = 0.5   # half the page's size
AFTER_SCALE = 0.5    # 1 semitone = 50 pixels


def _size(value, scale):
    """Scale a width or height such as '210mm' or '270.186'."""
    number = value.rstrip("abcdefghijklmnopqrstuvwxyz%")
    return f"{float(number) * scale:.10g}{value[len(number):]}"


def _picture(path, view_box, scale):
    """The file at path on a white background, showing view_box at scale."""
    tree = etree.parse(path)
    root = tree.getroot()
    if view_box is None:
        view_box = root.get("viewBox")
        width, height = _size(root.get("width"), scale), _size(root.get("height"), scale)
    else:
        _, _, w, h = (float(n) for n in view_box.split())
        width, height = f"{w * scale:.10g}", f"{h * scale:.10g}"
    root.set("viewBox", view_box)
    root.set("width", width)
    root.set("height", height)
    x, y, w, h = view_box.split()
    background = etree.Element(f"{SVG}rect", id="picture-background",
                               x=x, y=y, width=w, height=h,
                               style="fill:#ffffff;stroke:none")
    root.insert(0, background)
    return etree.tostring(tree, xml_declaration=True, encoding="UTF-8") + b"\n"


def pictures():
    """Every picture, as {file name: bytes}."""
    made = {}
    for name in NAMES:
        formatted = os.path.join(EXAMPLES, f"{name}-formatted.svg")
        full_view = etree.parse(formatted).getroot().find(f"{SVG}view[@id='full-view']")
        made[f"{name}-before.svg"] = _picture(
            os.path.join(EXAMPLES, f"{name}.svg"), None, BEFORE_SCALE)
        made[f"{name}-after.svg"] = _picture(formatted, full_view.get("viewBox"), AFTER_SCALE)
    return made


def main():
    os.makedirs(PICTURES, exist_ok=True)
    for name, data in pictures().items():
        with open(os.path.join(PICTURES, name), "wb") as f:
            f.write(data)
        print(os.path.relpath(os.path.join(PICTURES, name), ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
