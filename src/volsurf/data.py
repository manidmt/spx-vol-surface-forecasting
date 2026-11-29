"""Loading of the cleaned volatility surfaces."""

from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
SURFACE_PATH = PROCESSED / "surface_clean.pkl"
HOLDOUT_START = pd.Timestamp("2026-10-08")

# name -> file; ``spx_v1`` is the 2019-2026 SPX surface of the first dataset, the ``_v2`` surfaces
# are built by ``python -m volsurf.dataset`` (2005-2026, with a mask of flat-extrapolated points)
SURFACES = {
    "spx_v1": SURFACE_PATH,
    "spx_v2": PROCESSED / "surface_v2_spx.pkl",
    "ndx_v2": PROCESSED / "surface_v2_ndx.pkl",
    "rut_v2": PROCESSED / "surface_v2_rut.pkl",
}
DEFAULT_SURFACE = "spx_v1"


def surface_file(name: str) -> Path:
    """Path of the surface called ``name``; ``ValueError`` naming the known surfaces otherwise."""
    if name not in SURFACES:
        raise ValueError(f"unknown surface {name!r}; known surfaces: {', '.join(SURFACES)}")
    return SURFACES[name]


def flat_mask_file(name: str) -> Path:
    """Path of the flat-wing mask saved next to surface ``name`` (version-2 surfaces only)."""
    path = surface_file(name)
    if not name.endswith("_v2"):
        raise ValueError(f"surface {name!r} has no flat-wing mask; only the _v2 surfaces do")
    return path.with_name(f"{path.stem}_flat.pkl")


def drop_holdout(df: pd.DataFrame, include_holdout: bool = False) -> pd.DataFrame:
    """Drop rows dated on or after ``HOLDOUT_START`` unless ``include_holdout`` is True."""
    if include_holdout:
        return df
    return df.loc[df.index < HOLDOUT_START]


def load_surface(path: Path = SURFACE_PATH, include_holdout: bool = False) -> pd.DataFrame:
    """Load a cleaned surface (bad prints are NaN); the hold-out is dropped by default."""
    return drop_holdout(pd.read_pickle(path), include_holdout)


def flat_days(name: str, index: pd.DatetimeIndex, include_holdout: bool = False) -> pd.DatetimeIndex:
    """Days of ``index`` whose forecast touches a flat-extrapolated point of surface ``name``.

    A forecast for day ``t`` starts from the level of ``t-1`` (the previous date of the surface)
    and is scored on ``t``, so a day is returned when either has a flagged point.
    """
    mask = drop_holdout(pd.read_pickle(flat_mask_file(name)), include_holdout)
    flagged = mask.any(axis=1)
    touched = flagged | flagged.shift(1, fill_value=False)
    return index[index.isin(touched.index[touched.to_numpy()])]


def grid_shape(surface: pd.DataFrame) -> tuple[int, int]:
    """Return (n_tenors, n_moneyness) from the unique column levels."""
    return (
        surface.columns.get_level_values("tenor").nunique(),
        surface.columns.get_level_values("moneyness").nunique(),
    )
