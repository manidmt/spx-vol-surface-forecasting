"""Build the version-2 surfaces (SPX, NDX, RUT, SX5E, DAX): ``python -m volsurf.dataset``.

Sources (Bloomberg ``OVDV``, fields ``<tenor>_IMPVOL_<m>%MNY_DF``, 7 tenors x 9 moneyness):

- SPX: 2005-01-03 → 2018-12-31 from the second visit, 2019-01-02 → 2026-10-07 from the first visit
  (the data behind ``surface_clean.pkl``) and the hold-out (from 2026-10-08) from the second visit.
  The second visit's hold-out files start on 2026-09-01; on the overlap with the first visit they
  must match exactly, which is checked before splicing.
- NDX and RUT: one download each from the second visit, 2005-01-03 → hold-out.
- SX5E and DAX: third visit, Excel workbooks of BDH bands saved with cached values (read with
  ``volsurf.bdh``), up to 2026-10-07 (nothing was downloaded from the hold-out). SX5E 2006-2026
  (2005 has no values; the 80 % and 120 % wings are missing at source until 2010-10-18 and stay
  NaN); DAX 2012-2026, whose 2021 band of the 12-24 month tenors failed in the main workbook and
  comes from a second one. Bands and sources that overlap must agree exactly
  (``volsurf.bdh.merge_pieces``); dates with no value at all are dropped.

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

from volsurf.bdh import merge_pieces, read_bands, to_grid_piece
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
VISIT3 = RAW / "visita3_2026-12-13"

TENORS = ["30DAY", "60DAY", "3MTH", "6MTH", "12MTH", "18MTH", "24MTH"]
MONEYNESS = [80.0, 90.0, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0, 120.0]
US_INDICES = ("spx", "ndx", "rut")
EU_INDICES = ("sx5e", "dax")
INDICES = US_INDICES + EU_INDICES

# Third-visit sources of the European grids: (workbook under VISIT3, sheet); every band is read.
_SX5E_EARLY, _SX5E = "17_SX5E_2005_2011_VAL.xlsx", "D_Europa_05_06_07_15_16_VAL.xlsx"
_DAX_R1, _DAX_7X9 = "I1_DAX_R1_por_anios_VAL.xlsx", "extra_astra/03_DAX_7x9_VAL.xlsx"
_DAX_2021 = "extra_astra/04_DAX_2021_largos_v2_VAL.xlsx"
EU_SOURCES: dict[str, list[tuple[str, str]]] = {
    "sx5e": [
        (_SX5E_EARLY, "30D_a_6M"),
        (_SX5E_EARLY, "12M_a_24M"),
        (_SX5E, "06_30D_a_6M"),
        (_SX5E, "15_12M_a_24M"),
    ],
    "dax": [
        *((_DAX_R1, f"R1_{t}") for t in ("30DAY", "3MTH", "6MTH")),
        *((_DAX_7X9, f"DAX_{t}") for t in ("60DAY", "12MTH", "18MTH", "24MTH")),
        *((_DAX_2021, f"DAX_{t}_2021") for t in ("12MTH", "18MTH", "24MTH")),
    ],
}
EU_TICKERS = {"sx5e": "SX5E Index", "dax": "DAX Index"}
# Bands Bloomberg returned as an error ("Number of fields exceeds max of 25"), replaced by _DAX_2021.
# Any other error band makes the build fail.
EU_ERROR_BANDS: dict[str, set[tuple[str, str, str]]] = {
    "sx5e": set(),
    "dax": {(_DAX_7X9, f"DAX_{t}", "20210101 — 20211231") for t in ("12MTH", "18MTH", "24MTH")},
}

FLAT_WING = ("30DAY", 80.0, 90.0)  # (tenor, wing, inner neighbour) set to NaN when equal
DETECTOR_THRESHOLD = 15.0  # vol points; the largest real case in the SPX is about 10
SUSPECT_THRESHOLD = 6.0  # vol points; real moves in the SPX score at most about 6 (notebook 04)
DEGENERATE_WIDTH = 0.5  # vol points; a smile whose nine points span less than this is degenerate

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
    "sx5e": [
        ("2014-06-04", "24MTH"),  # whole smile near 38.4 between 17.5
        ("2014-10-10", "60DAY"),  # 105 % at 33.2 between 16.4 and 18.2
        ("2020-03-25", "12MTH"),  # flat smile near 36.9 between 25
        ("2022-05-25", "24MTH"),  # flat smile near 37.6 between 20.5
        ("2023-04-17", "12MTH"),  # flat smile near 31.8 between 17.5
        ("2023-10-16", "12MTH"),  # flat smile near 30.5 between 17.2
        ("2023-11-13", "12MTH"),  # constant smile at 30.8 between 15.5
        ("2026-03-16", "60DAY"),  # 120 % at 73.9 between 19.0 and 17.7
    ],
    "dax": [
        ("2014-08-22", "30DAY"),  # 80 % at 112.7 between 31.2 and 33.8
        ("2014-09-24", "30DAY"),  # 90 % at 39.8 between 22.6 and 23.4
        ("2014-12-16", "30DAY"),  # 90 % at 65.8 between 31.0 and 28.8
        ("2015-02-03", "30DAY"),  # 102.5 % at 83.0 between 19.4 and 17.8
        ("2017-12-12", "24MTH"),  # flat smile near 30.6 between 16.4
        ("2019-02-14", "30DAY"),  # 120 % at 71.7 between 21.1 and 15.3
        ("2022-12-28", "24MTH"),  # constant smile at 40.2 between 23
        ("2024-09-12", "12MTH"),  # flat smile near 30.0 between 15.7
        ("2024-10-21", "3MTH"),  # inverted put wing, 80 % at 16.0 between 27.1 and 59.4
        ("2024-10-22", "3MTH"),  # 80 % at 59.4 and 90 % at 28.7, the second bad day in a row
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


def degenerate_smiles(surface: pd.DataFrame, width: float = DEGENERATE_WIDTH) -> pd.DataFrame:
    """Dates x tenors: True where the nine points of the smile are finite and span less than ``width``."""
    parts = {}
    for tenor in TENORS:
        smile = surface[tenor]
        span = smile.max(axis=1) - smile.min(axis=1)
        parts[tenor] = (span < width) & smile.notna().all(axis=1)
    return pd.DataFrame(parts)


def suspect_days(
    surface: pd.DataFrame, threshold: float = SUSPECT_THRESHOLD, width: float = DEGENERATE_WIDTH
) -> pd.Series:
    """Days with a point whose ``point_mismatch`` exceeds ``threshold`` or with a degenerate smile.

    Used only to filter evaluated days (robustness check R3 of the European surfaces): bad prints
    smaller than ``DETECTOR_THRESHOLD`` stay in the surfaces. ``point_mismatch`` uses the next day,
    so this is an ex-post data-quality filter, applied alike to every model.
    """
    scores = point_mismatch(surface)
    return (scores > threshold).any(axis=1) | degenerate_smiles(surface, width).any(axis=1)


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


def read_xlsx_grid(
    sources: list[tuple[str, str]],
    ticker: str,
    expected_errors: set[tuple[str, str, str]],
    root: Path = VISIT3,
) -> pd.DataFrame:
    """The full grid assembled from every band of ``sources`` (workbook under ``root``, sheet).

    Every band must be for ``ticker``; the bands Bloomberg returned as an error must be exactly
    ``expected_errors`` (workbook, sheet, band label). Overlapping values must agree. Dates with no
    value are dropped; every grid column must be present. ``ValueError`` otherwise.
    """
    pieces, errors = [], set()
    for book, sheet in sources:
        for band in read_bands(root / book, sheet):
            if band.ticker != ticker:
                raise ValueError(f"{book}/{sheet}/{band.label}: ticker {band.ticker!r}, expected {ticker!r}")
            if band.error is not None:
                errors.add((book, sheet, band.label))
            else:
                pieces.append(to_grid_piece(band.frame))
    if errors != expected_errors:
        raise ValueError(f"unexpected error bands: {sorted(errors ^ expected_errors)}")
    grid = merge_pieces(pieces)
    missing = grid_columns().difference(grid.columns)
    if len(missing):
        raise ValueError(f"{ticker}: grid points missing from every source: {list(missing)}")
    grid = grid.reindex(columns=grid_columns()).sort_index().astype(float)
    return grid.loc[grid.notna().any(axis=1)]


def raw_european(index: str) -> pd.DataFrame:
    """The raw SX5E or DAX grid of the third visit."""
    return read_xlsx_grid(EU_SOURCES[index], EU_TICKERS[index], EU_ERROR_BANDS[index])


def raw_grid(index: str) -> pd.DataFrame:
    """The raw (uncleaned) grid of ``index``."""
    if index == "spx":
        return raw_spx()
    if index in EU_INDICES:
        return raw_european(index)
    return raw_index(index)


def build(index: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(clean surface, mask of the flat-extrapolated points it still holds) for ``index``."""
    raw = raw_grid(index)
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
    """Build and save the surfaces; prints a summary of the period before the hold-out only."""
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
