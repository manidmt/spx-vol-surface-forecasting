"""Loading and hold-out partitioning of cleaned volatility surfaces and flat-wing masks."""

import uuid
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
SURFACE_PATH = PROCESSED / "surface_clean.pkl"
HOLDOUT_START = pd.Timestamp("2026-10-08")

# name -> primary file (< HOLDOUT_START); ``spx_v1`` is the 2019-2026 SPX surface of the first
# dataset, the ``_v2`` surfaces are built by ``python -m volsurf.dataset`` (US indices 2005-2026,
# SX5E 2006-2026, DAX 2012-2026; each with a mask of flat-extrapolated points). Hold-out rows
# (>= HOLDOUT_START) live in ``*_holdout.pkl`` sidecars.
SURFACES = {
    "spx_v1": SURFACE_PATH,
    "spx_v2": PROCESSED / "surface_v2_spx.pkl",
    "ndx_v2": PROCESSED / "surface_v2_ndx.pkl",
    "rut_v2": PROCESSED / "surface_v2_rut.pkl",
    "sx5e_v2": PROCESSED / "surface_v2_sx5e.pkl",
    "dax_v2": PROCESSED / "surface_v2_dax.pkl",
}
DEFAULT_SURFACE = "spx_v1"


def surface_file(name: str) -> Path:
    """Path of the primary surface called ``name``; ``ValueError`` naming known surfaces otherwise."""
    if name not in SURFACES:
        raise ValueError(f"unknown surface {name!r}; known surfaces: {', '.join(SURFACES)}")
    return SURFACES[name]


def flat_mask_file(name: str) -> Path:
    """Path of the primary flat-wing mask saved next to surface ``name`` (version-2 surfaces only)."""
    path = surface_file(name)
    if not name.endswith("_v2"):
        raise ValueError(f"surface {name!r} has no flat-wing mask; only the _v2 surfaces do")
    return path.with_name(f"{path.stem}_flat.pkl")


def holdout_file(path: Path) -> Path:
    """Path of the ``*_holdout.pkl`` sidecar paired with primary pickle ``path``."""
    p = Path(path)
    return p.with_name(f"{p.stem}_holdout{p.suffix}")


def surface_holdout_file(name: str) -> Path:
    """Path of the hold-out sidecar paired with surface ``name``."""
    return holdout_file(surface_file(name))


def flat_mask_holdout_file(name: str) -> Path:
    """Path of the hold-out sidecar paired with the flat-wing mask of surface ``name``."""
    return holdout_file(flat_mask_file(name))


def drop_holdout(df: pd.DataFrame, include_holdout: bool = False) -> pd.DataFrame:
    """Drop rows dated on or after ``HOLDOUT_START`` unless ``include_holdout`` is True."""
    if include_holdout:
        return df
    return df.loc[df.index < HOLDOUT_START]


def split_holdout(
    df: pd.DataFrame, cutoff: pd.Timestamp = HOLDOUT_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition ``df`` into ``(primary, holdout)`` at ``cutoff`` (primary < cutoff <= holdout)."""
    return df.loc[df.index < cutoff].copy(), df.loc[df.index >= cutoff].copy()


def _validate_index(df: pd.DataFrame, path: Path) -> None:
    if not df.index.is_unique:
        dup = df.index[df.index.duplicated()][0]
        raise ValueError(f"{path.name}: duplicate date(s) in index, first {dup}")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{path.name}: index dates must be sorted ascending")


def _write_pickle_atomic(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        df.to_pickle(tmp)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_partitioned(
    df: pd.DataFrame, primary_path: Path, cutoff: pd.Timestamp = HOLDOUT_START
) -> tuple[Path, Path | None]:
    """Write ``df`` split at ``cutoff`` into ``primary_path`` and its ``*_holdout.pkl`` sidecar.

    If ``df`` contains no rows at or after ``cutoff``, any stale hold-out sidecar on disk is
    removed so it cannot contaminate later ``include_holdout=True`` reads.
    """
    primary_path = Path(primary_path)
    _validate_index(df, primary_path)
    primary, holdout = split_holdout(df, cutoff)
    _write_pickle_atomic(primary, primary_path)
    sidecar = holdout_file(primary_path)
    if len(holdout) > 0:
        _write_pickle_atomic(holdout, sidecar)
        return primary_path, sidecar
    sidecar.unlink(missing_ok=True)
    return primary_path, None


def _load_partitioned(path: Path, include_holdout: bool = False) -> pd.DataFrame:
    """Load a primary pickle, combining its ``*_holdout.pkl`` sidecar only when ``include_holdout=True``.

    When ``include_holdout`` is False (default), the hold-out sidecar is never opened or inspected;
    if ``path`` is a legacy mixed pickle containing hold-out rows, those rows are dropped.

    When ``include_holdout`` is True:
    - If no sidecar exists, ``path`` is returned as stored (supporting legacy mixed pickles and
      datasets without hold-out rows).
    - If a sidecar exists, ``path`` must hold only dates ``< HOLDOUT_START`` and the sidecar only
      dates ``>= HOLDOUT_START``, with matching columns and unique ascending dates; stale,
      conflicting, or duplicated partitions raise ``ValueError``.
    """
    path = Path(path)
    primary = pd.read_pickle(path)
    _validate_index(primary, path)
    if not include_holdout:
        return drop_holdout(primary, include_holdout=False)

    sidecar = holdout_file(path)
    if not sidecar.exists():
        return primary

    if (primary.index >= HOLDOUT_START).any():
        raise ValueError(
            f"conflicting partitions: {path.name} contains hold-out rows (>= {HOLDOUT_START.date()}) "
            f"while sidecar {sidecar.name} also exists"
        )
    holdout = pd.read_pickle(sidecar)
    _validate_index(holdout, sidecar)
    if not holdout.columns.equals(primary.columns):
        raise ValueError(f"hold-out sidecar {sidecar.name} columns do not match {path.name}")
    if (holdout.index < HOLDOUT_START).any():
        bad = holdout.index[holdout.index < HOLDOUT_START][0]
        raise ValueError(
            f"stale or mispartitioned hold-out sidecar {sidecar.name}: "
            f"contains pre-hold-out date {bad.date()} (< {HOLDOUT_START.date()})"
        )
    if len(holdout) == 0:
        return primary
    if len(primary) == 0:
        return holdout
    overlap = primary.index.intersection(holdout.index)
    if len(overlap) > 0:
        raise ValueError(f"duplicate dates between {path.name} and {sidecar.name}, first {overlap[0].date()}")
    combined = pd.concat([primary, holdout])
    _validate_index(combined, path)
    return combined


def load_surface(path: Path = SURFACE_PATH, include_holdout: bool = False) -> pd.DataFrame:
    """Load a cleaned surface (bad prints are NaN); reads only primary unless ``include_holdout=True``."""
    return _load_partitioned(path, include_holdout=include_holdout)


def load_flat_mask(path: Path, include_holdout: bool = False) -> pd.DataFrame:
    """Load a flat-wing mask; reads only primary unless ``include_holdout=True``."""
    return _load_partitioned(path, include_holdout=include_holdout)


def flat_days(name: str, index: pd.DatetimeIndex, include_holdout: bool = False) -> pd.DatetimeIndex:
    """Days of ``index`` whose forecast touches a flat-extrapolated point of surface ``name``.

    A forecast for day ``t`` starts from the level of ``t-1`` (the previous date of the surface)
    and is scored on ``t``, so a day is returned when either has a flagged point.
    """
    mask = load_flat_mask(flat_mask_file(name), include_holdout=include_holdout)
    flagged = mask.any(axis=1)
    touched = flagged | flagged.shift(1, fill_value=False)
    return index[index.isin(touched.index[touched.to_numpy()])]


def grid_shape(surface: pd.DataFrame) -> tuple[int, int]:
    """Return (n_tenors, n_moneyness) from the unique column levels."""
    return (
        surface.columns.get_level_values("tenor").nunique(),
        surface.columns.get_level_values("moneyness").nunique(),
    )
