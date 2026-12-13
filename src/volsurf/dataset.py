"""Build the version-2 surfaces (SPX, NDX, RUT, 2005-2026): ``python -m volsurf.dataset``.

Sources (Bloomberg ``OVDV``, fields ``<tenor>_IMPVOL_<m>%MNY_DF``, 7 tenors x 9 moneyness):

- SPX: 2005-01-03 → 2018-12-31 from the second visit, 2019-01-02 → 2026-10-07 from the first visit
  (the data behind ``surface_clean.pkl``) and the hold-out (from 2026-10-08) from the second visit.
  The second visit's hold-out files start on 2026-09-01; on the overlap with the first visit they
  must match exactly, which is checked before splicing.
- NDX and RUT: one download each from the second visit, 2005-01-03 → hold-out.

Cleaning, fixed before any model is run on these data:

1. **Flat 30-day put wing.** Bloomberg sometimes extrapolates the 30-day smile flat below 90 %, so
   the 80 % point is an exact copy of the 90 % point. Those 80 % values are set to NaN.
2. **Bad prints.** A reviewed list of (date, tenor) smiles that are Bloomberg errors (a spike in one
   tenor that the adjacent tenors do not share). The whole smile is set to NaN, as for the
   2022-09-20 SPX print of the first dataset. ``point_mismatch`` is the detector used to find them.

Flat extrapolation also occurs at other tenors and in the call wing; it is left in the surface but
recorded in a companion mask (``flat_wing_mask``, restricted to the points left), saved next to
each surface, so that its effect can be measured. Every frame has the format of
``surface_clean.pkl``: float64, dates (``date``) x ``(tenor, moneyness)`` columns in the fixed grid
order. Both the surface and its flat-wing mask are physically partitioned at ``HOLDOUT_START`` into
a primary pickle (dates strictly before ``HOLDOUT_START``) and a ``*_holdout.pkl`` sidecar (dates
on or after ``HOLDOUT_START``); ``volsurf.data.load_surface`` and ``load_flat_mask`` read only the
primary file by default and combine the sidecar only when ``include_holdout=True``.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.data import (
    HOLDOUT_START,
    PROCESSED,
    SURFACES,
    drop_holdout,
    flat_mask_file,
    flat_mask_holdout_file,
    save_partitioned,
    surface_holdout_file,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "bloomberg"
VISIT2 = RAW / "visita2_2026-11-28" / "parsed"

TENORS = ["30DAY", "60DAY", "3MTH", "6MTH", "12MTH", "18MTH", "24MTH"]
MONEYNESS = [80.0, 90.0, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0, 120.0]
INDICES = ("spx", "ndx", "rut")

FLAT_WING = ("30DAY", 80.0, 90.0)  # (tenor, wing, inner neighbour) set to NaN when equal
DETECTOR_THRESHOLD = 15.0  # vol points; the largest real case in the SPX is about 10

BAD_PRINTS: dict[str, list[tuple[str, str]]] = {
    "spx": [("2022-09-20", "30DAY")],  # U-shaped smile, ATM 47 with every other tenor near 25
    "ndx": [
        ("2005-10-20", "3MTH"),  # whole smile near 1.8
        ("2014-06-23", "6MTH"),  # 102.5 % at 68.5 between 14.1 and 14.0
        ("2015-06-24", "12MTH"),  # 120 % at 28.9 between 12.5 and 12.9
        ("2015-06-26", "12MTH"),  # 120 % at 67.4 between 12.9 and 14.2
        ("2025-04-30", "30DAY"),  # 80 % at 59.0 between 41.2 and 37.3
    ],
    "rut": [
        ("2015-02-06", "12MTH"),  # 120 % at 110.2, distorted smile
        ("2015-02-06", "18MTH"),  # same day, 120 % and ATM distorted
        ("2015-02-06", "24MTH"),
        ("2015-04-20", "6MTH"),  # ATM at 35.4 between 18.3 and 17.9
    ],
}


def grid_columns() -> pd.MultiIndex:
    """The 63 ``(tenor, moneyness)`` columns in the order of ``surface_clean.pkl``."""
    return pd.MultiIndex.from_product([TENORS, MONEYNESS], names=["tenor", "moneyness"])


def read_smile_csv(path: Path) -> pd.DataFrame:
    """One tenor's CSV (``date``, optional ``ticker``, ``<tenor>_IMPVOL_<m>%MNY_DF`` columns).

    Returns float64 dates x moneyness (as floats), in the order of ``MONEYNESS``. Raises
    ``ValueError`` if the dates are not sorted and unique, or if the moneyness set differs.
    """
    raw = pd.read_csv(path)
    raw = raw.drop(columns=[c for c in ("ticker",) if c in raw.columns])
    index = pd.DatetimeIndex(pd.to_datetime(raw.pop("date")), name="date")
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError(f"{path.name}: dates must be sorted with no duplicates")
    moneyness = raw.columns.str.extract(r"IMPVOL_([\d.]+)%", expand=False).astype(float)
    if sorted(moneyness) != MONEYNESS:
        raise ValueError(f"{path.name}: moneyness {list(moneyness)} differs from {MONEYNESS}")
    columns = pd.Index(moneyness, name="moneyness")
    frame = pd.DataFrame(raw.to_numpy(dtype=float), index=index, columns=columns)
    return frame[MONEYNESS]


def read_grid(path_for: Callable[[str], Path]) -> pd.DataFrame:
    """All seven tenors, ``path_for(tenor)`` giving each CSV; the union of their dates."""
    grid = pd.concat({t: read_smile_csv(path_for(t)) for t in TENORS}, axis=1, names=["tenor", "moneyness"])
    return grid.reindex(columns=grid_columns()).astype(float)


def splice(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate date-disjoint pieces in order; ``ValueError`` if they overlap or are out of order."""
    for before, after in zip(parts, parts[1:], strict=False):
        if len(before) and len(after) and not before.index[-1] < after.index[0]:
            raise ValueError(
                f"pieces overlap or are out of order: {before.index[-1].date()} >= {after.index[0].date()}"
            )
    return pd.concat(parts)


def check_overlap(old: pd.DataFrame, new: pd.DataFrame, stop: pd.Timestamp = HOLDOUT_START) -> int:
    """Check that two downloads agree on their common dates before ``stop``; returns the day count.

    Only dates before ``stop`` are compared, so hold-out values are never inspected. Raises
    ``ValueError`` if any common value differs (NaNs must coincide).
    """
    common = old.index.intersection(new.index)
    common = common[common < stop]
    a, b = old.loc[common].to_numpy(dtype=float), new.loc[common, old.columns].to_numpy(dtype=float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not same.all():
        day = common[np.where(~same.all(axis=1))[0][0]]
        raise ValueError(f"the two downloads differ on {(~same).sum()} values, first on {day.date()}")
    return len(common)


def flat_put_wing(surface: pd.DataFrame, rule: tuple = FLAT_WING) -> pd.Series:
    """Dates on which the wing point of ``rule`` is an exact copy of its inner neighbour."""
    tenor, wing, inner = rule
    return surface[(tenor, wing)] == surface[(tenor, inner)]


def flat_wing_mask(surface: pd.DataFrame) -> pd.DataFrame:
    """Every point that is an exact copy of its inner neighbour (flat extrapolation).

    Walks outward from the ATM point of each smile on both sides: a point is flat when it equals
    the next point towards the ATM. ATM is never flat. Same shape as ``surface``, boolean.
    """
    mask = pd.DataFrame(False, index=surface.index, columns=surface.columns)
    atm = MONEYNESS.index(100.0)
    sides = [MONEYNESS[atm::-1], MONEYNESS[atm:]]  # towards the puts, towards the calls
    for tenor in TENORS:
        for side in sides:
            for inner, outer in zip(side, side[1:], strict=False):
                mask[(tenor, outer)] = surface[(tenor, outer)] == surface[(tenor, inner)]
    return mask


def apply_bad_prints(surface: pd.DataFrame, prints: list[tuple[str, str]]) -> pd.DataFrame:
    """Copy of ``surface`` with each (date, tenor) smile set to NaN; ``KeyError`` if a date is absent."""
    out = surface.copy()
    for date, tenor in prints:
        day = pd.Timestamp(date)
        if day not in out.index:
            raise KeyError(f"bad print date {date} is not in the surface")
        out.loc[day, tenor] = np.nan
    return out


def point_mismatch(surface: pd.DataFrame) -> pd.DataFrame:
    """Bad-print detector of notebook 04, per point.

    For each point, its deviation from the mean of the previous and next day, compared with the
    same deviation at the same moneyness of the adjacent tenors: the smallest absolute difference.
    A real move shows up in the adjacent tenors too and scores low; a bad print scores high.
    """
    dev = surface - (surface.shift(1) + surface.shift(-1)) / 2
    parts = {}
    for i, tenor in enumerate(TENORS):
        adjacent = [t for t in TENORS[max(i - 1, 0) : i + 2] if t != tenor]
        diffs = np.stack([(dev[tenor] - dev[t]).abs().to_numpy() for t in adjacent])
        smallest = np.min(np.where(np.isnan(diffs), np.inf, diffs), axis=0)
        parts[tenor] = pd.DataFrame(smallest, index=surface.index, columns=dev[tenor].columns)
    out = pd.concat(parts, axis=1, names=["tenor", "moneyness"])
    return out.where(np.isfinite(out))


def detect_bad_prints(surface: pd.DataFrame, threshold: float = DETECTOR_THRESHOLD) -> pd.Series:
    """Points whose ``point_mismatch`` exceeds ``threshold`` (Series indexed by date, tenor, moneyness)."""
    scores = point_mismatch(surface).stack(["tenor", "moneyness"])
    return scores[scores > threshold]


def clean(surface: pd.DataFrame, index: str) -> pd.DataFrame:
    """Apply the flat-wing rule and the bad-print list of ``index`` to a raw grid."""
    out = surface.copy()
    out.loc[flat_put_wing(out), FLAT_WING[:2]] = np.nan
    return apply_bad_prints(out, BAD_PRINTS[index])


def raw_spx() -> pd.DataFrame:
    """The spliced raw SPX grid (old second-visit history, first visit, second-visit hold-out)."""
    early = read_grid(lambda t: VISIT2 / f"ovdv_2005_2018_{t}.csv")
    first = read_grid(lambda t: RAW / "ovdv_impvol" / f"SPX_IMPVOL_{t}.csv")
    late = read_grid(lambda t: VISIT2 / f"ovdv_holdout_{t}.csv")
    check_overlap(first, late)
    return splice([early, drop_holdout(first), late.loc[late.index >= HOLDOUT_START]])


def raw_index(index: str) -> pd.DataFrame:
    """The raw NDX or RUT grid of the second visit (primary CSVs plus their ``*_holdout.csv`` sidecars)."""
    primary = read_grid(lambda t: VISIT2 / f"new_{index.upper()}_{t}.csv")
    late = read_grid(lambda t: VISIT2 / f"new_{index.upper()}_{t}_holdout.csv")
    return splice([drop_holdout(primary), late.loc[late.index >= HOLDOUT_START]])


def build(index: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(clean surface, mask of the flat-extrapolated points it still holds) for ``index``."""
    raw = raw_spx() if index == "spx" else raw_index(index)
    surface = clean(raw, index)
    return surface, flat_wing_mask(raw) & surface.notna()


def surface_path(index: str) -> Path:
    return SURFACES[f"{index}_v2"]


def surface_holdout_path(index: str) -> Path:
    return surface_holdout_file(f"{index}_v2")


def flat_mask_path(index: str) -> Path:
    return flat_mask_file(f"{index}_v2")


def flat_mask_holdout_path(index: str) -> Path:
    return flat_mask_holdout_file(f"{index}_v2")


def main(argv: list[str] | None = None) -> None:
    """Build and save the three surfaces; prints a summary of the period before the hold-out only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", nargs="+", choices=INDICES, default=list(INDICES))
    args = parser.parse_args(argv)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for index in args.indices:
        surface, flat = build(index)
        save_partitioned(surface, surface_path(index))
        save_partitioned(flat, flat_mask_path(index))
        seen, seen_flat = drop_holdout(surface), drop_holdout(flat)
        complete = int(np.isfinite(seen.to_numpy()).all(axis=1).sum())
        print(
            f"{index}: {seen.index[0].date()} → {seen.index[-1].date()}, {len(seen)} days before the "
            f"hold-out, {complete} complete; flat points left in the surface on "
            f"{int(seen_flat.any(axis=1).sum())} days -> {surface_path(index)}"
        )


if __name__ == "__main__":
    main()
