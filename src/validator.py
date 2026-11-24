#!/usr/bin/env python3
"""
validator.py — Strict Validator for Kaggle "Squares in Squares" (n = 1..1000)

Implements 100% of Kaggle's official metric (including the 2026-10-29 update)
plus the team's strict zero-overlap protocol:
  - CSV schema: id,n,square_id,x,y,angle (exact 500,500 rows for n=1..1000)
  - Numeric bounds: finite, <=100 chars per literal, |x|,|y| <= 1e4, |angle| <= 100
  - Canonical angle check option: angle in [0, pi/2)
  - Float64 round-trip certification (matches Kaggle's IEEE-754 float64 parsing)
  - Broad-phase AABB with 1e-7 padding (matches Kaggle 2026-10-29 metric)
  - Separating Axis Theorem (SAT) in float64 + exact mpmath interval arithmetic
    certification (50/100/200 digits) for borderline/touching pairs
  - Shapely float64 polygon interior-intersection cross-check
  - Optional strict virtual-side exclusion check (side = 1 + eps, default eps=1e-9)
  - Score formula: score(n) = L / sqrt(n) - 1, Global = sum_{n=1..1000} score(n)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import mpmath
import numpy as np
from shapely.geometry import Polygon

HALF_PI = math.pi / 2.0
MAX_COORD = 1e4
MAX_ANGLE = 100.0
MAX_LITERAL_LEN = 100
BBOX_PAD = 1e-7
SAT_BORDERLINE = 1e-8


def _exact_in_text(v: float) -> bool:
    """True when repr(v), the text written to the CSV, is exactly the binary value v
    (dyadic decimals such as 3.5 or 0.25), so any CSV parser reads v back exactly."""
    from decimal import Decimal
    return Decimal(repr(v)) == Decimal(v)


@dataclass
class PuzzleValidationResult:
    n: int
    valid: bool
    L: float
    score: float
    min_sat_gap: float
    reason: str = "ok"
    min_x: float = 0.0
    min_y: float = 0.0
    max_x: float = 0.0
    max_y: float = 0.0


def baseline_L(n: int) -> float:
    return float(math.isqrt(n - 1) + 1) if n > 0 else 0.0


def puzzle_score(n: int, L: float) -> float:
    return L / math.sqrt(n) - 1.0


def canonicalize_squares(
    squares: Sequence[Sequence[float]],
    safety_scale: float = 0.0,
) -> np.ndarray:
    """
    Return an (n, 3) float64 array with:
      - angles folded into [0, pi/2)
      - optional isotropic center expansion by (1 + safety_scale) to guarantee
        strict positive clearance after float64 round-trip
      - translated so min_x == 0.0 and min_y == 0.0
    """
    arr = np.asarray(squares, dtype=np.float64).copy()
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (n, 3), got {arr.shape}")

    # Fold angles strictly into [0, pi/2)
    angles = np.mod(arr[:, 2], HALF_PI)
    angles = np.where(angles >= HALF_PI - 1e-15, 0.0, angles)
    angles = np.where(np.abs(angles) < 1e-15, 0.0, angles)
    arr[:, 2] = angles

    if safety_scale > 0.0 and len(arr) > 1:
        cx = float(np.mean(arr[:, 0]))
        cy = float(np.mean(arr[:, 1]))
        arr[:, 0] = cx + (arr[:, 0] - cx) * (1.0 + safety_scale)
        arr[:, 1] = cy + (arr[:, 1] - cy) * (1.0 + safety_scale)

    # Shift to anchor min_x = 0, min_y = 0
    c = np.abs(np.cos(arr[:, 2]))
    s = np.abs(np.sin(arr[:, 2]))
    half_ext = 0.5 * (c + s)
    min_x = float(np.min(arr[:, 0] - half_ext))
    min_y = float(np.min(arr[:, 1] - half_ext))
    arr[:, 0] -= min_x
    arr[:, 1] -= min_y

    # Apply float64 round-trip representation
    for i in range(arr.shape[0]):
        arr[i, 0] = float(repr(float(arr[i, 0])))
        arr[i, 1] = float(repr(float(arr[i, 1])))
        arr[i, 2] = float(repr(float(arr[i, 2])))
        if arr[i, 2] >= HALF_PI:
            arr[i, 2] = 0.0

    return arr


def compute_bounding_square(arr: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Return (L, min_x, min_y, max_x, max_y) for an (n, 3) array of unit squares."""
    c = np.abs(np.cos(arr[:, 2]))
    s = np.abs(np.sin(arr[:, 2]))
    half_ext = 0.5 * (c + s)
    min_x = float(np.min(arr[:, 0] - half_ext))
    max_x = float(np.max(arr[:, 0] + half_ext))
    min_y = float(np.min(arr[:, 1] - half_ext))
    max_y = float(np.max(arr[:, 1] + half_ext))
    L = max(max_x - min_x, max_y - min_y)
    return L, min_x, min_y, max_x, max_y


def _square_polygon(x: float, y: float, angle: float, side: float = 1.0) -> Polygon:
    h = 0.5 * side
    ca = math.cos(angle)
    sa = math.sin(angle)
    dx1, dy1 = h * ca, h * sa
    dx2, dy2 = -h * sa, h * ca
    pts = (
        (x - dx1 - dx2, y - dy1 - dy2),
        (x + dx1 - dx2, y + dy1 - dy2),
        (x + dx1 + dx2, y + dy1 + dy2),
        (x - dx1 + dx2, y - dy1 + dy2),
    )
    return Polygon(pts)


def _sat_pair_gap_float64(
    xi: float, yi: float, ai: float,
    xj: float, yj: float, aj: float,
    side: float = 1.0,
) -> float:
    """
    Compute exact float64 SAT separation between two squares of given side.
    Returns max separation across the 4 edge-normal axes:
      > 0: strictly separated
      = 0: touching
      < 0: overlapping (magnitude = minimum penetration depth)
    """
    dx = xj - xi
    dy = yj - yi
    h = 0.5 * side

    ci, si = math.cos(ai), math.sin(ai)
    cj, sj = math.cos(aj), math.sin(aj)

    # Cosine and sine of relative angle (aj - ai)
    c_rel = abs(ci * cj + si * sj)
    s_rel = abs(-si * cj + ci * sj)
    proj_other = h * (c_rel + s_rel)
    sum_ext = h + proj_other

    # Axes of square i: (ci, si) and (-si, ci)
    g1 = abs(dx * ci + dy * si) - sum_ext
    g2 = abs(-dx * si + dy * ci) - sum_ext
    # Axes of square j: (cj, sj) and (-sj, cj)
    g3 = abs(dx * cj + dy * sj) - sum_ext
    g4 = abs(-dx * sj + dy * cj) - sum_ext

    return max(g1, g2, g3, g4)


def _sat_pair_certified_interval(
    xi: float, yi: float, ai: float,
    xj: float, yj: float, aj: float,
    side: float = 1.0,
) -> bool:
    """
    High-precision interval arithmetic certification matching Kaggle's official metric.
    Tests 50, 100, 200 and 500 decimal digits (same ladder as Kaggle's metric).
    Returns True ONLY if provably non-overlapping (separation interval lower
    bound >= 0 along at least one separating axis).
    """
    # Exact fast-path for axis-aligned squares with angle == 0
    if ai == 0.0 and aj == 0.0 and side == 1.0:
        # Exact IEEE-754 check via mpmath with exact binary values
        with mpmath.workdps(50):
            dx = abs(mpmath.mpf(xj) - mpmath.mpf(xi))
            dy = abs(mpmath.mpf(yj) - mpmath.mpf(yi))
            return bool(dx >= 1 or dy >= 1)

    saved_dps = mpmath.iv.dps
    try:
        return _certify_interval_ladder(xi, yi, ai, xj, yj, aj, side)
    finally:
        mpmath.iv.dps = saved_dps


def _certify_interval_ladder(xi, yi, ai, xj, yj, aj, side) -> bool:
    for dps in (50, 100, 200, 500):
        mpmath.iv.dps = dps
        iv = mpmath.iv
        h = iv.mpf(side) / 2
        dx = iv.mpf(xj) - iv.mpf(xi)
        dy = iv.mpf(yj) - iv.mpf(yi)
        ai_iv = iv.mpf(ai)
        aj_iv = iv.mpf(aj)
        ci, si = iv.cos(ai_iv), iv.sin(ai_iv)
        cj, sj = iv.cos(aj_iv), iv.sin(aj_iv)

        c_rel = abs(ci * cj + si * sj)
        s_rel = abs(-si * cj + ci * sj)
        sum_ext = h * (1 + c_rel + s_rel)

        gaps = (
            abs(dx * ci + dy * si) - sum_ext,
            abs(-dx * si + dy * ci) - sum_ext,
            abs(dx * cj + dy * sj) - sum_ext,
            abs(-dx * sj + dy * cj) - sum_ext,
        )
        # Certified separated if any axis has lower bound >= 0
        if any(g.a >= 0 for g in gaps):
            return True
        # Certified overlapping if all axes have upper bound < 0
        if all(g.b < 0 for g in gaps):
            return False
    return False


from fractions import Fraction
UPRIGHT_CONTACT_MARGIN = Fraction(22, 10 ** 12)   # 2.2e-11, same rule as rotated pairs


def _find_candidate_pairs(arr: np.ndarray, pad: float = BBOX_PAD) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast sweep-and-prune broad-phase along x-axis using AABB padded by `pad`.
    Returns integer arrays (idx_i, idx_j) with idx_i < idx_j whose padded AABBs intersect.
    """
    n = arr.shape[0]
    if n <= 1:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    c = np.abs(np.cos(arr[:, 2]))
    s = np.abs(np.sin(arr[:, 2]))
    half_ext = 0.5 * (c + s) + pad
    xmin = arr[:, 0] - half_ext
    xmax = arr[:, 0] + half_ext
    ymin = arr[:, 1] - half_ext
    ymax = arr[:, 1] + half_ext

    order = np.argsort(xmin, kind="mergesort")
    xmin_o = xmin[order]
    xmax_o = xmax[order]
    ymin_o = ymin[order]
    ymax_o = ymax[order]

    # Vectorized upper-bound lookup via searchsorted
    right_bounds = np.searchsorted(xmin_o, xmax_o, side="right")
    i_list: List[np.ndarray] = []
    j_list: List[np.ndarray] = []
    for a in range(n - 1):
        rb = int(right_bounds[a])
        if rb <= a + 1:
            continue
        ys_min = ymin_o[a + 1:rb]
        ys_max = ymax_o[a + 1:rb]
        mask = (ys_min <= ymax_o[a]) & (ys_max >= ymin_o[a])
        if np.any(mask):
            bs = np.nonzero(mask)[0] + (a + 1)
            ia = order[a]
            ibs = order[bs]
            i_list.append(np.minimum(ia, ibs))
            j_list.append(np.maximum(ia, ibs))

    if not i_list:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(i_list), np.concatenate(j_list)


def _sat_gaps_vectorized(
    arr: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    side: float = 1.0,
) -> np.ndarray:
    """Vectorized float64 SAT separation for all candidate pairs."""
    dx = arr[idx_j, 0] - arr[idx_i, 0]
    dy = arr[idx_j, 1] - arr[idx_i, 1]
    ai = arr[idx_i, 2]
    aj = arr[idx_j, 2]

    h = 0.5 * side
    ci, si = np.cos(ai), np.sin(ai)
    cj, sj = np.cos(aj), np.sin(aj)

    c_rel = np.abs(ci * cj + si * sj)
    s_rel = np.abs(-si * cj + ci * sj)
    sum_ext = h * (1.0 + c_rel + s_rel)

    g1 = np.abs(dx * ci + dy * si) - sum_ext
    g2 = np.abs(-dx * si + dy * ci) - sum_ext
    g3 = np.abs(dx * cj + dy * sj) - sum_ext
    g4 = np.abs(-dx * sj + dy * cj) - sum_ext

    return np.maximum(np.maximum(g1, g2), np.maximum(g3, g4))


def validate_puzzle(
    n: int,
    squares: Sequence[Sequence[float]],
    check_canonical_angle: bool = False,
    virtual_side_eps: float = 0.0,
    use_shapely_crosscheck: bool = True,
    round_trip_float64: bool = True,
) -> PuzzleValidationResult:
    """
    Validate a single puzzle of n unit squares.

    Parameters
    ----------
    n : int
        Puzzle size (1..1000).
    squares : sequence of (x, y, angle)
        Square centers and rotation angles in radians.
    check_canonical_angle : bool
        If True, require 0 <= angle < pi/2.
    virtual_side_eps : float
        If > 0 (e.g., 1e-9), require zero overlap even for virtual square side (1 + eps)
        on any pair where at least one square is rotated (angle != 0).
    use_shapely_crosscheck : bool
        If True, cross-check rotated/borderline pairs with Shapely float64 Polygon intersection.
    round_trip_float64 : bool
        If True, simulate Kaggle CSV float64 text round-trip before certifying.
    """
    bl = baseline_L(n)
    bl_score = puzzle_score(n, bl)

    if len(squares) != n:
        return PuzzleValidationResult(
            n, False, bl, bl_score, -1.0, f"Expected {n} squares, got {len(squares)}"
        )

    arr = np.asarray(squares, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (n, 3):
        return PuzzleValidationResult(
            n, False, bl, bl_score, -1.0, f"Expected shape ({n}, 3), got {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        return PuzzleValidationResult(n, False, bl, bl_score, -1.0, "Non-finite value present")

    if (
        np.any(np.abs(arr[:, 0]) > MAX_COORD)
        or np.any(np.abs(arr[:, 1]) > MAX_COORD)
        or np.any(np.abs(arr[:, 2]) > MAX_ANGLE)
    ):
        return PuzzleValidationResult(
            n, False, bl, bl_score, -1.0, "Coordinate or angle exceeds Kaggle bounds"
        )

    if round_trip_float64:
        arr = arr.copy()
        for i in range(n):
            for col in range(3):
                s_val = repr(float(arr[i, col]))
                if len(s_val) > MAX_LITERAL_LEN:
                    return PuzzleValidationResult(
                        n, False, bl, bl_score, -1.0, f"Literal exceeds 100 chars at square {i}"
                    )
                arr[i, col] = float(s_val)

    if check_canonical_angle:
        if np.any(arr[:, 2] < 0.0) or np.any(arr[:, 2] >= HALF_PI):
            bad_idx = int(np.nonzero((arr[:, 2] < 0.0) | (arr[:, 2] >= HALF_PI))[0][0])
            return PuzzleValidationResult(
                n, False, bl, bl_score, -1.0,
                f"Angle {arr[bad_idx, 2]} not in canonical [0, pi/2) at square {bad_idx}"
            )

    L, min_x, min_y, max_x, max_y = compute_bounding_square(arr)
    if L < math.sqrt(n) - 1e-7:
        return PuzzleValidationResult(
            n, False, bl, bl_score, -1.0,
            f"Impossible container side L={L:.12f} < sqrt({n}) - 1e-7"
        )

    # Measure relative to square 0 (as in Kaggle 2026-10-29 metric)
    arr_rel = arr.copy()
    arr_rel[:, 0] -= arr[0, 0]
    arr_rel[:, 1] -= arr[0, 1]

    pad = max(BBOX_PAD, virtual_side_eps + BBOX_PAD)
    idx_i, idx_j = _find_candidate_pairs(arr_rel, pad=pad)
    if len(idx_i) == 0:
        return PuzzleValidationResult(
            n=n, valid=True, L=L, score=puzzle_score(n, L),
            min_sat_gap=math.inf, reason="ok",
            min_x=min_x, min_y=min_y, max_x=max_x, max_y=max_y,
        )

    gaps = _sat_gaps_vectorized(arr_rel, idx_i, idx_j, side=1.0)
    min_gap = float(np.min(gaps))

    # Immediate rejection on clear overlap
    if min_gap < -1e-12:
        k = int(np.argmin(gaps))
        return PuzzleValidationResult(
            n, False, bl, bl_score, min_gap,
            f"Overlap detected (SAT float64) between squares {idx_i[k]} and {idx_j[k]}: gap={min_gap:.3e}"
        )

    # Exact certification for borderline/touching pairs (gap <= 1e-8)
    borderline = np.nonzero(gaps <= SAT_BORDERLINE)[0]
    poly_cache: dict[int, Polygon] = {}
    for k in borderline:
        i = int(idx_i[k])
        j = int(idx_j[k])
        xi, yi, ai = float(arr_rel[i, 0]), float(arr_rel[i, 1]), float(arr_rel[i, 2])
        xj, yj, aj = float(arr_rel[j, 0]), float(arr_rel[j, 1]), float(arr_rel[j, 2])

        if ai == 0.0 and aj == 0.0:
            # Exact dyadic rational check (100% equivalent to infinite-precision interval arithmetic)
            dx_exact = abs(Fraction(xj) - Fraction(xi))
            dy_exact = abs(Fraction(yj) - Fraction(yi))
            if dx_exact < 1 and dy_exact < 1:
                return PuzzleValidationResult(
                    n, False, bl, bl_score, float(gaps[k]),
                    f"Exact axis-aligned overlap between squares {i} and {j}: gap={float(gaps[k]):.3e}"
                )
            # Kaggle reads the CSV text: a (near-)zero gap between upright squares is only
            # safe when both coordinates on the separating axis are written exactly by their
            # repr (dyadic values such as 3.5). Otherwise the decimal values differ from the
            # binary ones and the parser may land one ulp inside: Kaggle rejects such a
            # contact ("overlap undecidable"); 68 window recompositions were lost this way.
            sep_x, sep_y = dx_exact - 1, dy_exact - 1
            if max(sep_x, sep_y) < UPRIGHT_CONTACT_MARGIN:
                c = 0 if sep_x >= sep_y else 1
                if not (_exact_in_text(float(arr[i, c])) and _exact_in_text(float(arr[j, c]))):
                    return PuzzleValidationResult(
                        n, False, bl, bl_score, float(gaps[k]),
                        f"Upright contact at non-exact decimal coordinates between squares {i} and {j} "
                        f"(gap {float(max(sep_x, sep_y)):.3e} < {float(UPRIGHT_CONTACT_MARGIN):.1e}): undecidable for Kaggle"
                    )
        else:
            if not _sat_pair_certified_interval(xi, yi, ai, xj, yj, aj, side=1.0):
                return PuzzleValidationResult(
                    n, False, bl, bl_score, float(gaps[k]),
                    f"Failed exact interval certification between squares {i} and {j}: gap={float(gaps[k]):.3e}"
                )
            if use_shapely_crosscheck:
                if i not in poly_cache:
                    poly_cache[i] = _square_polygon(xi, yi, ai, side=1.0)
                if j not in poly_cache:
                    poly_cache[j] = _square_polygon(xj, yj, aj, side=1.0)
                inter_area = poly_cache[i].intersection(poly_cache[j]).area
                if inter_area > 1e-12:
                    return PuzzleValidationResult(
                        n, False, bl, bl_score, float(gaps[k]),
                        f"Shapely overlap area={inter_area:.3e} between squares {i} and {j}"
                    )

    # Optional team safety margin check (virtual side = 1 + virtual_side_eps) on rotated pairs
    if virtual_side_eps > 0.0:
        rot_mask = (arr_rel[idx_i, 2] != 0.0) | (arr_rel[idx_j, 2] != 0.0)
        if np.any(rot_mask):
            ri = idx_i[rot_mask]
            rj = idx_j[rot_mask]
            vgaps = _sat_gaps_vectorized(arr_rel, ri, rj, side=1.0 + virtual_side_eps)
            min_vgap = float(np.min(vgaps))
            if min_vgap < 0.0:
                k = int(np.argmin(vgaps))
                return PuzzleValidationResult(
                    n, False, bl, bl_score, min_gap,
                    f"Failed safety margin (virtual side 1+{virtual_side_eps:.1e}) "
                    f"between squares {ri[k]} and {rj[k]}: vgap={min_vgap:.3e}"
                )
            # Also Shapely cross-check the tightest rotated pairs (within 1e-6)
            if use_shapely_crosscheck:
                close_rot = np.nonzero(vgaps <= 1e-6)[0]
                for k in close_rot:
                    i = int(ri[k])
                    j = int(rj[k])
                    if i not in poly_cache:
                        poly_cache[i] = _square_polygon(
                            float(arr_rel[i, 0]), float(arr_rel[i, 1]), float(arr_rel[i, 2]), side=1.0
                        )
                    if j not in poly_cache:
                        poly_cache[j] = _square_polygon(
                            float(arr_rel[j, 0]), float(arr_rel[j, 1]), float(arr_rel[j, 2]), side=1.0
                        )
                    inter_area = poly_cache[i].intersection(poly_cache[j]).area
                    if inter_area > 1e-12:
                        return PuzzleValidationResult(
                            n, False, bl, bl_score, min_gap,
                            f"Shapely overlap area={inter_area:.3e} between rotated squares {i} and {j}"
                        )

    return PuzzleValidationResult(
        n=n,
        valid=True,
        L=L,
        score=puzzle_score(n, L),
        min_sat_gap=min_gap,
        reason="ok",
        min_x=min_x,
        min_y=min_y,
        max_x=max_x,
        max_y=max_y,
    )


def validate_json_file(
    path: Path,
    check_canonical_angle: bool = True,
    virtual_side_eps: float = 1e-9,
) -> PuzzleValidationResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    n = int(data["n"])
    squares = data["squares"]
    res = validate_puzzle(
        n=n,
        squares=squares,
        check_canonical_angle=check_canonical_angle,
        virtual_side_eps=virtual_side_eps,
        use_shapely_crosscheck=True,
        round_trip_float64=True,
    )
    return res


def validate_csv_file(
    path: Path,
    check_canonical_angle: bool = False,
    virtual_side_eps: float = 0.0,
    verbose: bool = True,
) -> Tuple[bool, float, List[PuzzleValidationResult]]:
    """
    Validate a full Kaggle submission CSV (or ZIP containing a single CSV).
    Checks exact header, sequential IDs 0..500499, all puzzles n=1..1000,
    and zero-overlap certification for every puzzle.
    """
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path, "r")
        csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in zip, found {csv_names}")
        raw_stream = zf.open(csv_names[0], "r")
        lines_iter: Iterable[str] = (line.decode("utf-8") for line in raw_stream)
    else:
        zf = None
        raw_stream = open(path, "r", encoding="utf-8", newline="")
        lines_iter = raw_stream

    expected_header = ["id", "n", "square_id", "x", "y", "angle"]
    by_n: dict[int, List[Tuple[int, float, float, float]]] = {}
    row_count = 0
    schema_errors: List[str] = []

    try:
        reader = csv.reader(lines_iter)
        header = next(reader, None)
        if header != expected_header:
            schema_errors.append(f"Invalid header: {header} != {expected_header}")
        for row in reader:
            if len(row) != 6:
                schema_errors.append(f"Row {row_count}: expected 6 cols, got {len(row)}")
                break
            rid_s, n_s, sq_s, x_s, y_s, a_s = row
            if (
                len(x_s) > MAX_LITERAL_LEN
                or len(y_s) > MAX_LITERAL_LEN
                or len(a_s) > MAX_LITERAL_LEN
            ):
                schema_errors.append(f"Row {row_count}: numeric literal > 100 chars")
                break
            try:
                rid = int(rid_s)
                n_val = int(n_s)
                sq_id = int(sq_s)
                x = float(x_s)
                y = float(y_s)
                a = float(a_s)
            except ValueError as e:
                schema_errors.append(f"Row {row_count}: parse error: {e}")
                break
            if rid != row_count:
                schema_errors.append(f"Row {row_count}: id={rid} not sequential")
                break
            by_n.setdefault(n_val, []).append((sq_id, x, y, a))
            row_count += 1
    finally:
        raw_stream.close()
        if zf is not None:
            zf.close()

    if row_count != 500_500:
        schema_errors.append(f"Expected 500500 rows, got {row_count}")

    if schema_errors:
        if verbose:
            for err in schema_errors:
                print(f"[SCHEMA ERROR] {err}", file=sys.stderr)
        return False, float("inf"), []

    results: List[PuzzleValidationResult] = []
    total_score = 0.0
    all_valid = True

    for n in range(1, 1001):
        entries = by_n.get(n, [])
        if len(entries) != n:
            all_valid = False
            bl = baseline_L(n)
            res = PuzzleValidationResult(
                n, False, bl, puzzle_score(n, bl), -1.0,
                f"Expected {n} rows for n={n}, got {len(entries)}"
            )
            results.append(res)
            total_score += res.score
            continue

        # Check square_id is 0..n-1
        entries.sort(key=lambda t: t[0])
        if [e[0] for e in entries] != list(range(n)):
            all_valid = False
            bl = baseline_L(n)
            res = PuzzleValidationResult(
                n, False, bl, puzzle_score(n, bl), -1.0,
                f"Invalid square_id sequence for n={n}"
            )
            results.append(res)
            total_score += res.score
            continue

        sq_coords = [(e[1], e[2], e[3]) for e in entries]
        res = validate_puzzle(
            n=n,
            squares=sq_coords,
            check_canonical_angle=check_canonical_angle,
            virtual_side_eps=virtual_side_eps,
            use_shapely_crosscheck=True,
            round_trip_float64=False,  # already parsed from exact CSV strings
        )
        if not res.valid:
            all_valid = False
            if verbose:
                print(f"[INVALID] n={n}: {res.reason}", file=sys.stderr)
        results.append(res)
        total_score += res.score

    if verbose:
        valid_count = sum(1 for r in results if r.valid)
        improved_count = sum(1 for r in results if r.valid and r.L < baseline_L(r.n) - 1e-9)
        baseline_total = sum(puzzle_score(n, baseline_L(n)) for n in range(1, 1001))
        print(f"File: {path}")
        print(f"Valid puzzles: {valid_count}/1000 | Improved vs grid: {improved_count}/1000")
        print(f"Baseline Score: {baseline_total:.6f}")
        print(f"Global Score  : {total_score:.6f} (Gain: {baseline_total - total_score:+.6f})")

    return all_valid, total_score, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict Kaggle Squares-in-Squares Validator")
    parser.add_argument("target", type=Path, help="Path to CSV, ZIP, JSON file, or JSON directory")
    parser.add_argument("--eps", type=float, default=0.0, help="Virtual-side safety margin (e.g., 1e-9)")
    parser.add_argument("--canonical-angles", action="store_true", help="Require angles in [0, pi/2)")
    parser.add_argument(
        "--strict", action="store_true",
        help="Team protocol mode: same as --canonical-angles --eps 1e-9",
    )
    args = parser.parse_args()
    if args.strict:
        args.canonical_angles = True
        args.eps = max(args.eps, 1e-9)

    target: Path = args.target
    if target.is_dir():
        json_files = sorted(target.glob("n_*.json"))
        ok = 0
        fail = 0
        for jf in json_files:
            res = validate_json_file(
                jf,
                check_canonical_angle=args.canonical_angles,
                virtual_side_eps=args.eps,
            )
            if res.valid:
                ok += 1
            else:
                fail += 1
                print(f"[FAIL] {jf.name}: {res.reason}", file=sys.stderr)
        print(f"Validated {ok}/{ok + fail} JSON files in {target}")
        return 0 if fail == 0 else 1

    if target.suffix.lower() == ".json":
        res = validate_json_file(
            target,
            check_canonical_angle=args.canonical_angles,
            virtual_side_eps=args.eps,
        )
        print(
            f"n={res.n} valid={res.valid} L={res.L:.10f} score={res.score:.10f} "
            f"min_gap={res.min_sat_gap:.3e} reason={res.reason}"
        )
        return 0 if res.valid else 1

    all_valid, _, _ = validate_csv_file(
        target,
        check_canonical_angle=args.canonical_angles,
        virtual_side_eps=args.eps,
        verbose=True,
    )
    return 0 if all_valid else 1


if __name__ == "__main__":
    sys.exit(main())
