"""Unit tests for the horizontal border cross-check algorithm."""

from __future__ import annotations

import numpy as np
import pytest

from app import border
from app.border import (
    LABEL_DIFF,
    LABEL_OK,
    LABEL_OUTSIDE,
    LABEL_REVIEW,
    BorderValidationError,
)


def make_base(h=40, w=128, level=100, n_units=4, seed=0):
    """Base map of `n_units` identical tiles with mild per-pixel texture."""
    rng = np.random.default_rng(seed)
    uw = w // n_units
    tile = level + rng.integers(-2, 3, size=(h, uw))
    base = np.concatenate([tile.copy() for _ in range(n_units)], axis=1).astype(np.uint8)
    return base, uw


def test_build_strip_equal_width_units_and_clipping():
    strip = border.build_strip([0, 4, 128, 44], 32, 64, 200)
    assert strip.n_units == 4 and strip.unit_width == 32
    assert strip.cells[0] == (0, 4, 32, 44)
    assert strip.cells[-1] == (96, 4, 128, 44)
    assert strip.rect == (0, 4, 128, 44)
    # swapped / clipped coordinates are normalized to a divisible width
    s2 = border.build_strip([192, 50, -8, 2], 32, 64, 200)
    assert s2.rect == (0, 2, 192, 50)
    assert s2.n_units == 6  # width 192 / 32
    assert s2.cells[0][1] == 2 and s2.cells[0][3] == 50


def test_build_strip_rejects_non_divisible_and_out_of_range_counts():
    with pytest.raises(BorderValidationError):
        border.build_strip([0, 0, 100, 10], 30, 40, 200)  # 100 % 30 != 0
    with pytest.raises(BorderValidationError):
        border.build_strip([0, 0, 64, 10], 32, 40, 200)   # only 2 units
    with pytest.raises(BorderValidationError):
        border.build_strip([0, 0, 144, 10], 16, 40, 200)  # 9 units > 8
    with pytest.raises(BorderValidationError):
        border.build_strip(None, 16, 40, 200)
    with pytest.raises(BorderValidationError):
        border.build_strip([0, 0, 0, 0], 16, 40, 200)
    with pytest.raises(BorderValidationError):
        border.build_strip([0, 0, 64, 10], 0, 40, 200)


def test_normalize_excluded_and_tolerance():
    assert border.normalize_excluded(None, 4) == []
    assert border.normalize_excluded([3, 1, 1], 4) == [3, 1]
    with pytest.raises(BorderValidationError):
        border.normalize_excluded([4], 4)
    with pytest.raises(BorderValidationError):
        border.normalize_excluded([0, 1, 2, 3], 4)  # all removed
    assert border.validate_tolerance(0) == 0
    with pytest.raises(BorderValidationError):
        border.validate_tolerance(-1)
    with pytest.raises(BorderValidationError):
        border.validate_tolerance(256)


def test_identical_units_all_ok_with_two_plus_references():
    base, uw = make_base()
    missing = np.zeros_like(base, dtype=bool)
    strip = border.build_strip([0, 0, 128, 40], uw, 40, 128)
    labels, medians, counts = border.cross_check(base, missing, strip, tolerance=5, excluded=[])
    assert (labels[strip.y0:strip.y1, strip.x0:strip.x1] == LABEL_OK).all()
    # every pixel has 3 references (4 units minus itself)
    assert (counts[strip.y0:strip.y1, strip.x0:strip.x1] == 3).all()
    assert not np.isnan(medians[strip.y0:strip.y1, strip.x0:strip.x1]).any()
    # outside the strip everything is LABEL_OUTSIDE
    assert (labels[:, strip.x1:] == LABEL_OUTSIDE).all()


def test_self_never_referenced_and_span_rule_triggers_review():
    # Deterministic base: four identical flat units, one outlier pixel.
    uw, h, n = 32, 40, 4
    base = np.full((h, uw * n), 100, dtype=np.uint8)
    missing = np.zeros_like(base, dtype=bool)
    base[0, 3 * uw] = 200  # same relative position, foreign value in unit 3
    strip = border.build_strip([0, 0, uw * n, h], uw, h, uw * n)

    labels, medians, counts = border.cross_check(base, missing, strip, tolerance=5, excluded=[])
    # Units 0..2 at relative (0,0) reference values include the 200 outlier
    # -> span 100 > 5 -> 待核对.
    for i in range(3):
        assert labels[0, i * uw] == LABEL_REVIEW
    # Unit 3 itself: references are the three identical 100 values,
    # span 0 <= 5, median 100, |200-100| > 5 -> 差异.
    assert labels[0, 3 * uw] == LABEL_DIFF
    assert medians[0, 3 * uw] == pytest.approx(100.0)
    assert counts[0, 3 * uw] == 3


def test_excluded_unit_is_checked_but_not_a_reference():
    uw, h, n = 32, 40, 4
    base = np.full((h, uw * n), 100, dtype=np.uint8)
    missing = np.zeros_like(base, dtype=bool)
    base[0, 3 * uw] = 200  # unit 3 carries the foreign motif
    strip = border.build_strip([0, 0, uw * n, h], uw, h, uw * n)

    labels, _med, counts = border.cross_check(base, missing, strip, 5, excluded=[3])
    # Units 0..2 now reference only each other: identical -> 一致, 2 refs.
    for i in range(3):
        assert labels[0, i * uw] == LABEL_OK
        assert counts[0, i * uw] == 2
    # Unit 3 is still judged against the others and stays 差异.
    assert labels[0, 3 * uw] == LABEL_DIFF
    # Unit 3 has 3 references (excluded status does not remove its own check);
    # other units have only 2 because unit 3 left the reference list.
    assert counts[0, 3 * uw] == 3


def test_missing_pixel_is_review_and_missing_references_are_ignored():
    uw, h, n = 32, 40, 4
    base = np.full((h, uw * n), 100, dtype=np.uint8)
    strip = border.build_strip([0, 0, uw * n, h], uw, h, uw * n)

    # The unit under test is itself 待补拍 -> 待核对 regardless of references.
    missing = np.zeros_like(base, dtype=bool)
    missing[0, 0] = True
    # Same relative position missing in two reference units -> only one
    # usable reference value remains for unit 0 -> also insufficient -> review.
    missing[0, uw] = True
    missing[0, 2 * uw] = True
    labels, _med, counts = border.cross_check(base, missing, strip, 5, excluded=[])
    assert labels[0, 0] == LABEL_REVIEW
    assert counts[0, 0] == 1

    # A different position where only one reference unit is reachable:
    # exclude two units and mark the remaining reference's pixel missing.
    missing2 = np.zeros_like(base, dtype=bool)
    missing2[1, uw] = True
    labels2, _m, counts2 = border.cross_check(base, missing2, strip, 5, excluded=[2, 3])
    # unit 0 now references only unit 1 (missing): zero usable -> review
    assert labels2[1, 0] == LABEL_REVIEW
    assert counts2[1, 0] == 0


def test_tolerance_boundary_is_inclusive():
    # Three reference values 100,100,104: span 4 within tolerance 5;
    # own value 105 -> |105-100| = 5 within tolerance -> OK.
    base, uw = make_base(n_units=4, level=100)
    missing = np.zeros_like(base, dtype=bool)
    base[:] = 100
    base[:, 3 * uw:] = 105  # whole unit 3 shifted +5
    strip = border.build_strip([0, 0, 128, 40], uw, 40, 128)
    labels, _, _ = border.cross_check(base, missing, strip, 5, excluded=[])
    assert (labels[:, 3 * uw:] == LABEL_OK).all()  # inclusive boundary
    base[:, 3 * uw:] = 106
    labels2, _, _ = border.cross_check(base, missing, strip, 5, excluded=[])
    assert (labels2[:, 3 * uw:] == LABEL_DIFF).all()  # 6 > 5


def test_incremental_matches_full_and_refreshes_every_unit():
    base, uw = make_base(n_units=4, level=100, seed=3)
    missing = np.zeros_like(base, dtype=bool)
    strip = border.build_strip([0, 0, 128, 40], uw, 40, 128)
    labels, med, cnt = border.cross_check(base, missing, strip, 5, excluded=[])

    # New base map: change one pixel in unit 2 (both gray and, separately,
    # missing status).
    base2 = base.copy()
    missing2 = missing.copy()
    base2[5, 2 * uw + 7] = 200
    missing2[6, 3] = True  # relative position (6,3)

    rel = border.changed_relative_positions(base, missing, base2, missing2, strip)
    assert rel[5, 7] and rel[6, 3]
    assert rel.sum() == 2

    merged_l, merged_m, merged_c, rel2, n_pos, stats = border.incremental_cross_check(
        base, missing, base2, missing2, strip, 5, [], labels, med, cnt
    )
    assert n_pos == 2
    # A full re-judgement on the new base map must match the merged result.
    full_l, full_m, full_c = border.cross_check(base2, missing2, strip, 5, excluded=[])
    band = (slice(strip.y0, strip.y1), slice(strip.x0, strip.x1))
    assert np.array_equal(merged_l[band], full_l[band])
    assert np.allclose(merged_m[band], full_m[band], equal_nan=True)
    assert np.array_equal(merged_c[band], full_c[band])
    # The changed relative position (5,7) is refreshed in EVERY unit: unit 2's
    # outlier makes every other unit's reference span exceed tolerance.
    for i in range(4):
        assert merged_l[5, i * uw + 7] == (LABEL_DIFF if i == 2 else LABEL_REVIEW)
    # Unchanged positions keep their previous verdict.
    assert merged_l[10, 0] == labels[10, 0] == LABEL_OK
    assert stats == border.count_labels(full_l, strip)


def test_incremental_no_change_keeps_arrays():
    base, uw = make_base(seed=5)
    missing = np.zeros_like(base, dtype=bool)
    strip = border.build_strip([0, 0, 128, 40], uw, 40, 128)
    labels, med, cnt = border.cross_check(base, missing, strip, 5, [])
    out = border.incremental_cross_check(
        base, missing, base.copy(), missing.copy(), strip, 5, [], labels, med, cnt
    )
    _l, _m, _c, rel, n_pos, _stats = out
    assert n_pos == 0 and not rel.any()
