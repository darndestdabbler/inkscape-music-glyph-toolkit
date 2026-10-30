# Change-log: Docs Reconciliation

Session 1 of 1. Reconciled this repo's docs with functionality that had
already shipped, so they stop signaling open work that is done.

## Fixes & Enhancements

* **Plan doc:** `docs/CNB-PROJECT-PLAN-20260224.md`'s Phase 4 ("Inkscape
  Extension Update") is now marked `✓ COMPLETE`, matching Phases 0–3 above
  it, with a short note on what shipped (`data-lilypond-*` attributes, the
  opt-out checkbox) and that it shipped prior to this session.
* **README gap:** Added documentation for the "Stem placemarkers" checkbox
  (semibreve/breve stemless notehead support). The feature was already
  implemented in `music_glyph_toolkit.py` (`stem_placemarkers` option) and
  the `.inx` UI, but the README never described it.
* **Confirmed accurate, no change needed:** README already documented the
  `data-lilypond-*` attribute set. No unqualified Clairnote SN / Chromatic
  Lyre Notation claims exist in this repo's docs (the one reference, in
  `docs/planning/project-plan.md`, is guidance to avoid such claims, not a
  violation of it).

## Test Coverage

No code changes; existing 87+22 test suite is unaffected.
