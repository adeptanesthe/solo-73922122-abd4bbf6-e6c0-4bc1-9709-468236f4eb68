"""Core algorithm for cross-checking the repeated units of a horizontal border.

Workflow
--------
A horizontal border strip (``rect``) is carved out of the already composited
base map and split into ``k`` equal-width units, where ``3 <= k <= 8``.
Every unit may be moved out of the *reference list* (``excluded``); an
excluded unit is still checked itself, it only stops serving as a reference
for the others.

For one pixel of one unit, only the gray levels of the *other* reference
units at the same relative position are collected. A level is ignored when
that unit's base-map pixel is flagged 待补拍 (``missing``). The median is
used only when:

* at least two usable reference values exist, and
* their span (max - min) stays within the gray tolerance.

Verdicts (per pixel):

* ``LABEL_REVIEW``  待核对 – the pixel itself is 待补拍, fewer than two
  reference values exist, or the reference span exceeds the tolerance;
* ``LABEL_DIFF``     差异 – the pixel's gray differs from the median by more
  than the tolerance;
* ``LABEL_OK``       一致 – within tolerance of an acceptable median;
* ``LABEL_OUTSIDE``  – pixels outside the strip.

After the base map is recomputed, only the relative positions whose gray
level or 待补拍 status changed are re-judged, and the verdict is refreshed
in every unit at those positions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

MIN_UNITS = 3
MAX_UNITS = 8
MIN_TOLERANCE = 0
MAX_TOLERANCE = 255

LABEL_OUTSIDE = -1
LABEL_OK = 0
LABEL_REVIEW = 1
LABEL_DIFF = 2

LABEL_NAMES = {
    LABEL_OK: "一致",
    LABEL_REVIEW: "待核对",
    LABEL_DIFF: "差异",
}


class BorderValidationError(ValueError):
    """Raised when a border strip / width / tolerance configuration is invalid."""


@dataclass(frozen=True)
class Strip:
    """A validated horizontal border strip divided into equal-width units."""

    x0: int
    y0: int
    x1: int
    y1: int
    unit_width: int
    cells: list  # list of (x0, y0, x1, y1), half-open, exactly unit_width wide

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def n_units(self) -> int:
        return len(self.cells)

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def _as_int(value, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise BorderValidationError(f"{name}必须是整数") from exc


def build_strip(rect, unit_width, h: int, w: int) -> Strip:
    """Normalize a border rectangle and split it into equal-width units.

    The strip width must be an exact multiple of ``unit_width`` producing
    between ``MIN_UNITS`` and ``MAX_UNITS`` units.
    """
    if rect is None:
        raise BorderValidationError("请先在底图上框选横向边饰")
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        raise BorderValidationError("边饰框必须是 [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (_as_int(v, "边饰框坐标") for v in rect)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0 = max(0, min(x0, w))
    x1 = max(0, min(x1, w))
    y0 = max(0, min(y0, h))
    y1 = max(0, min(y1, h))
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        raise BorderValidationError("边饰框面积为零，请重新框选")

    uw = _as_int(unit_width, "单元宽度")
    if uw <= 0:
        raise BorderValidationError("单元宽度必须为正整数")
    strip_w = x1 - x0
    if strip_w < uw * MIN_UNITS:
        raise BorderValidationError(
            f"边饰宽 {strip_w}px 按单元宽 {uw}px 不足 {MIN_UNITS} 个单元"
        )
    if strip_w % uw != 0:
        raise BorderValidationError(
            f"边饰宽 {strip_w}px 必须能被单元宽 {uw}px 整除，才能恰好等宽分单元"
        )
    n = strip_w // uw
    if n > MAX_UNITS:
        raise BorderValidationError(
            f"按单元宽 {uw}px 会得到 {n} 个单元，最多允许 {MAX_UNITS} 个，请加大单元宽度"
        )
    cells = [(x0 + i * uw, y0, x0 + (i + 1) * uw, y1) for i in range(n)]
    return Strip(x0, y0, x1, y1, uw, cells)


def normalize_excluded(excluded, n_units: int) -> list[int]:
    """Validate the indices moved out of the reference list."""
    if excluded is None:
        return []
    if not isinstance(excluded, (list, tuple)):
        raise BorderValidationError("移出参照名单必须是单元序号数组")
    out: list[int] = []
    for raw in excluded:
        idx = _as_int(raw, "单元序号")
        if not (0 <= idx < n_units):
            raise BorderValidationError(f"单元序号 {idx} 越界（共 {n_units} 个单元）")
        if idx not in out:
            out.append(idx)
    if len(out) >= n_units:
        raise BorderValidationError("至少要保留一个参照单元，不能全部移出")
    return out


def validate_tolerance(tolerance) -> int:
    tol = _as_int(tolerance, "灰度容差")
    if not (MIN_TOLERANCE <= tol <= MAX_TOLERANCE):
        raise BorderValidationError(
            f"灰度容差需在 {MIN_TOLERANCE}–{MAX_TOLERANCE} 之间"
        )
    return tol


def count_labels(labels: np.ndarray, strip: Strip) -> dict:
    """Per-unit and total counts of each verdict."""
    per_unit = []
    totals = {"ok": 0, "review": 0, "diff": 0}
    for i, (cx0, cy0, cx1, cy1) in enumerate(strip.cells):
        region = labels[cy0:cy1, cx0:cx1]
        c = {
            "unit": i,
            "ok": int(np.count_nonzero(region == LABEL_OK)),
            "review": int(np.count_nonzero(region == LABEL_REVIEW)),
            "diff": int(np.count_nonzero(region == LABEL_DIFF)),
        }
        per_unit.append(c)
        totals["ok"] += c["ok"]
        totals["review"] += c["review"]
        totals["diff"] += c["diff"]
    return {"per_unit": per_unit, "total": totals}


def cross_check(
    base: np.ndarray,
    missing: np.ndarray,
    strip: Strip,
    tolerance: int,
    excluded: list[int],
    rel_positions: np.ndarray | None = None,
):
    """Judge every (or a subset of) relative position of the border units.

    Parameters
    ----------
    base, missing
        Composite base map (uint8 HxW) and its 待补拍 mask (bool HxW).
    strip
        Result of :func:`build_strip`.
    tolerance
        Gray tolerance; both the reference span and |value - median| must be
        within it for an OK verdict.
    excluded
        Unit indices removed from the reference list.
    rel_positions
        Optional boolean (strip_height, unit_width) mask restricting the
        positions that are judged (incremental mode). Untouched positions are
        filled with :data:`LABEL_OUTSIDE` / NaN / 0 and the caller merges.

    Returns
    -------
    (labels, medians, counts) with the full HxW / HxW image footprint; only
    judged positions carry meaningful values.
    """
    h, w = base.shape
    n = strip.n_units
    uh, uw = strip.height, strip.unit_width
    excluded_set = set(excluded)
    base_f = base.astype(np.float64)

    if rel_positions is None:
        rel_positions = np.ones((uh, uw), dtype=bool)

    labels = np.full((h, w), LABEL_OUTSIDE, dtype=np.int8)
    medians = np.full((h, w), np.nan, dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.int16)

    # Per relative column, gather the (n_units x strip_height) values of all
    # units at that relative x position. Missing values become NaN so they are
    # excluded from the median / span statistics.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN slice")
        for rx in range(uw):
            if not rel_positions[:, rx].any():
                continue
            values = np.full((n, uh), np.nan, dtype=np.float64)
            miss_col = np.zeros((n, uh), dtype=bool)
            for i, (cx0, cy0, cx1, cy1) in enumerate(strip.cells):
                col = slice(cx0 + rx, cx0 + rx + 1)
                v = base_f[cy0:cy1, col].reshape(uh)
                m = missing[cy0:cy1, col].reshape(uh)
                miss_col[i] = m
                values[i, ~m] = v[~m]

            for i in range(n):
                rows = np.where(rel_positions[:, rx])[0]
                if rows.size == 0:
                    continue
                # References: other units only, and only units still on the
                # reference list. The unit under test never references itself,
                # even when it is not excluded.
                ref_idx = [j for j in range(n) if j != i and j not in excluded_set]
                refs = values[ref_idx][:, rows]  # (R, len(rows))
                own_missing = miss_col[i, rows]
                own_value = values[i, rows]

                n_ref = np.sum(~np.isnan(refs), axis=0)
                ref_max = np.nanmax(refs, axis=0)
                ref_min = np.nanmin(refs, axis=0)
                ref_span = ref_max - ref_min  # NaN when no reference exists
                med = np.nanmedian(refs, axis=0)

                insufficient = n_ref < 2
                # NaN spans / medians naturally fail the tolerance comparison,
                # so positions without usable references fall into review.
                span_bad = np.isnan(ref_span) | (ref_span > tolerance)
                review = own_missing | insufficient | span_bad
                diff = (~review) & (np.abs(own_value - med) > tolerance)

                cell = strip.cells[i]
                yy = cell[1] + rows
                xx = cell[0] + rx
                labels[yy, xx] = np.where(
                    diff, LABEL_DIFF, np.where(review, LABEL_REVIEW, LABEL_OK)
                )
                med_out = np.where(review, np.nan, med)
                medians[yy, xx] = med_out.astype(np.float32)
                counts[yy, xx] = n_ref.astype(np.int16)

    return labels, medians, counts


def changed_relative_positions(
    base_before: np.ndarray,
    missing_before: np.ndarray,
    base_after: np.ndarray,
    missing_after: np.ndarray,
    strip: Strip,
) -> np.ndarray:
    """Boolean (strip_height, unit_width) mask of relative positions.

    A relative position is "changed" when any unit's gray level or 待补拍
    status at that position differs between the two base maps.
    """
    uh, uw = strip.height, strip.unit_width
    changed = np.zeros((uh, uw), dtype=bool)
    for cx0, cy0, cx1, cy1 in strip.cells:
        block_b_b = base_before[cy0:cy1, cx0:cx1]
        block_a_b = base_after[cy0:cy1, cx0:cx1]
        block_b_m = missing_before[cy0:cy1, cx0:cx1]
        block_a_m = missing_after[cy0:cy1, cx0:cx1]
        changed |= (block_b_b != block_a_b) | (block_b_m != block_a_m)
    return changed


def incremental_cross_check(
    base_before: np.ndarray,
    missing_before: np.ndarray,
    base_after: np.ndarray,
    missing_after: np.ndarray,
    strip: Strip,
    tolerance: int,
    excluded: list[int],
    labels: np.ndarray,
    medians: np.ndarray,
    counts: np.ndarray,
):
    """Re-judge only relative positions changed between two base maps.

    The verdict at each changed position is refreshed in *every* unit. Other
    positions keep their previous verdict. Returns the merged arrays, the
    changed-position mask, the number of changed relative positions and fresh
    label counts.
    """
    rel_changed = changed_relative_positions(
        base_before, missing_before, base_after, missing_after, strip
    )
    if not rel_changed.any():
        return (
            labels,
            medians,
            counts,
            rel_changed,
            0,
            count_labels(labels, strip),
        )

    new_labels, new_medians, new_counts = cross_check(
        base_after,
        missing_after,
        strip,
        tolerance,
        excluded,
        rel_positions=rel_changed,
    )
    # Expand the relative mask over every unit cell and merge those pixels.
    cell_mask = np.zeros(labels.shape, dtype=bool)
    for cx0, cy0, cx1, cy1 in strip.cells:
        cell_mask[cy0:cy1, cx0:cx1] = rel_changed
    merged_labels = labels.copy()
    merged_medians = medians.copy()
    merged_counts = counts.copy()
    merged_labels[cell_mask] = new_labels[cell_mask]
    merged_medians[cell_mask] = new_medians[cell_mask]
    merged_counts[cell_mask] = new_counts[cell_mask]
    stats = count_labels(merged_labels, strip)
    n_pos = int(rel_changed.sum())
    return merged_labels, merged_medians, merged_counts, rel_changed, n_pos, stats
