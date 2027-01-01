"""Tests for tools/tutorial_pictures.py: the tutorial's pictures are current.

RUN (from the repository root):
  python -X utf8 -m pytest -q tools/test_tutorial_pictures.py
"""
import os
import sys

import pytest
from lxml import etree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tutorial_pictures  # noqa: E402

MADE = tutorial_pictures.pictures()


def test_pictures_are_the_before_and_after_of_each_example():
    assert sorted(MADE) == sorted(f"{n}-{w}.svg" for n in tutorial_pictures.NAMES
                                  for w in ("before", "after"))


def test_no_other_picture_is_in_the_folder():
    assert sorted(os.listdir(tutorial_pictures.PICTURES)) == sorted(MADE)


@pytest.mark.parametrize("name", sorted(MADE))
def test_picture_on_disk_is_what_the_script_makes(name):
    with open(os.path.join(tutorial_pictures.PICTURES, name), "rb") as f:
        assert f.read() == MADE[name], \
            f"{name} is stale: run python tools/tutorial_pictures.py"


@pytest.mark.parametrize("name", tutorial_pictures.NAMES)
def test_after_shows_the_full_view(name):
    formatted = etree.parse(os.path.join(tutorial_pictures.EXAMPLES, f"{name}-formatted.svg"))
    full_view = formatted.getroot().find(f"{tutorial_pictures.SVG}view").get("viewBox")
    root = etree.fromstring(MADE[f"{name}-after.svg"])
    assert root.get("viewBox") == full_view
    _, _, w, h = (float(n) for n in full_view.split())
    assert float(root.get("width")) == pytest.approx(w * tutorial_pictures.AFTER_SCALE)
    assert float(root.get("height")) == pytest.approx(h * tutorial_pictures.AFTER_SCALE)


@pytest.mark.parametrize("name", sorted(MADE))
def test_picture_has_a_white_background_first(name):
    root = etree.fromstring(MADE[name])
    first = root[0]
    assert first.tag == f"{tutorial_pictures.SVG}rect"
    assert first.get("id") == "picture-background"
    assert [first.get(k) for k in ("x", "y", "width", "height")] == root.get("viewBox").split()
    assert "fill:#ffffff" in first.get("style")


def test_before_is_the_page_at_half_size():
    root = etree.fromstring(MADE["solid-notehead-before.svg"])
    assert (root.get("width"), root.get("height"), root.get("viewBox")) == \
        ("105mm", "148.5mm", "0 0 210 297")
