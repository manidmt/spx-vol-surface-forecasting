"""How much of the forecast's edge over persistence is noise in the OVDV mark (pre-registered 2026-12-14).

For a listed contract ``c`` (fixed expiry and strike) observed on a session ``t`` and on the next
session ``t+1`` of the surface calendar:

- ``dc = IV_c(t+1) - IV_c(t)``: change of the contract's quoted implied vol;
- ``m_t(c)``: the OVDV mark at the contract's coordinates that day, moneyness ``100 K / S_t`` and
  calendar days to expiry ``tau_t``. Linear in moneyness between the 9 nodes and linear in total
  variance ``sigma^2 tau`` between the 7 tenors; no extrapolation (outside 80-120 % or 30D-24M the
  value is NaN) unless ``short_flat`` (an explicit sensitivity) keeps the 30D vol below 30 days;
- ``dm = m_{t+1}(c) - m_t(c)``: the mark *following the contract* (new moneyness, one day older);
- ``f``: the predicted surface for ``t+1`` read at ``(100 K / S_t, tau_t)`` minus ``m_t(c)``;
- ``g = m_t(c) - IV_c(t)``: the mark-contract gap on the same day.

Primary estimand ``R = Cov(f, dc) / Cov(f, dm) = beta_c / beta_m``. If ``f = a * (real dynamics) -
b * e_t`` with ``e_t`` a mark error that disappears the next day, the noise term only enters the
denominator. Every statistic is a function of per-unit sums, so the moving-block bootstrap
resamples units (sessions or rolls) through a count matrix.
"""

import numpy as np
import pandas as pd

from volsurf.models.baselines import TENOR_DAYS

TENORS = ["30DAY", "60DAY", "3MTH", "6MTH", "12MTH", "18MTH", "24MTH"]
MONEYNESS = np.array([80.0, 90.0, 95.0, 97.5, 100.0, 102.5, 105.0, 110.0, 120.0])
DAYS = np.array([TENOR_DAYS[t] for t in TENORS])
MAX_ABS_CHANGE = 15.0  # vol points: larger |dc| or |dm| are treated as quote errors

# ---------------------------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------------------------


def surface_cube(surface: pd.DataFrame) -> np.ndarray:
    """``(dates, 7 tenors, 9 moneyness)`` array of ``surface`` in ``TENORS`` x ``MONEYNESS`` order."""
    cols = pd.MultiIndex.from_product([TENORS, MONEYNESS])
    return (
        surface.reindex(columns=cols).to_numpy(dtype=float).reshape(len(surface), len(TENORS), len(MONEYNESS))
    )


def interpolate(cube: np.ndarray, x, tau, short_flat: bool = False) -> np.ndarray:
    """Implied vol (vol points) of each surface ``cube[i]`` at moneyness ``x[i]`` (%) and ``tau[i]`` days.

    Linear in moneyness between nodes, then linear in total variance between the bracketing
    tenors. NaN outside [80, 120] or [30, 730] days; with ``short_flat`` a ``tau`` in (0, 30) takes
    the 30D smile (linear total variance from zero at ``tau = 0``).
    """
    cube = np.asarray(cube, dtype=float)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    n = len(cube)
    rows = np.arange(n)
    j = np.clip(np.searchsorted(MONEYNESS, x, side="right") - 1, 0, len(MONEYNESS) - 2)
    w = (x - MONEYNESS[j]) / (MONEYNESS[j + 1] - MONEYNESS[j])
    smile = cube[rows, :, j] * (1 - w)[:, None] + cube[rows, :, j + 1] * w[:, None]  # (n, 7)
    k = np.clip(np.searchsorted(DAYS, tau, side="right") - 1, 0, len(DAYS) - 2)
    var = smile**2 * DAYS  # total variance in vol points^2 x days
    lo, hi = var[rows, k], var[rows, k + 1]
    total = lo + (tau - DAYS[k]) / (DAYS[k + 1] - DAYS[k]) * (hi - lo)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(total / tau)
    inside_x = (x >= MONEYNESS[0]) & (x <= MONEYNESS[-1])
    inside_t = (tau >= DAYS[0]) & (tau <= DAYS[-1])
    if short_flat:
        short = (tau > 0) & (tau < DAYS[0])
        out = np.where(short, smile[:, 0], out)
        inside_t |= short
    return np.where(inside_x & inside_t, out, np.nan)


# ---------------------------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------------------------


def path_pairs(path: pd.DataFrame, expiry, strike: float, unit, iv: str = "iv") -> pd.DataFrame:
    """Consecutive valid days of one contract's valuation ``path``: ``date``, ``next``, ``iv0``, ``iv1``.

    ``path`` is indexed by date (``straddle_monthly.value_path``). Whether ``next`` is really the
    following session is checked later by ``build_frame``.
    """
    d = path.index
    return pd.DataFrame(
        {
            "date": d[:-1],
            "next": d[1:],
            "expiry": pd.Timestamp(expiry),
            "strike": float(strike),
            "iv0": path[iv].to_numpy()[:-1],
            "iv1": path[iv].to_numpy()[1:],
            "unit": unit,
        }
    )


def build_frame(
    obs: pd.DataFrame,
    surface: pd.DataFrame,
    close: pd.Series,
    preds: dict[str, pd.DataFrame],
    short_flat: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Add ``x0, x1, tau0, tau1, m0, m1, dm, dc, g`` and ``f_<model>`` to ``obs``; drop invalid rows.

    ``obs`` has ``date`` (t), ``next`` (t+1), ``expiry``, ``strike``, ``iv0``, ``iv1`` and ``unit``.
    Rows are dropped, in this order and counted in the returned dict, when ``next`` is not the
    session after ``date`` in the surface calendar, the contract IV is missing on either day, the
    index close is missing on either day, or the mark is undefined on either day (moneyness or
    tenor out of range, or a missing node). ``f_<model>`` is NaN where that model has no forecast.
    """
    counts = {"input": len(obs)}
    cal = surface.index
    following = pd.Series(cal[1:], index=cal[:-1])
    o = obs.copy()
    o = o[o["next"].to_numpy() == o["date"].map(following).to_numpy()]
    counts["not_next_session"] = counts["input"] - len(o)
    n = len(o)
    o = o[np.isfinite(o["iv0"]) & np.isfinite(o["iv1"])]
    counts["no_contract_iv"] = n - len(o)
    n = len(o)
    o = o.assign(s0=close.reindex(o["date"]).to_numpy(), s1=close.reindex(o["next"]).to_numpy())
    o = o[np.isfinite(o["s0"]) & np.isfinite(o["s1"])]
    counts["no_close"] = n - len(o)
    n = len(o)
    o = o.assign(
        x0=100 * o["strike"] / o["s0"],
        x1=100 * o["strike"] / o["s1"],
        tau0=(o["expiry"] - o["date"]).dt.days.astype(float),
        tau1=(o["expiry"] - o["next"]).dt.days.astype(float),
    )
    cube = surface_cube(surface)
    pos = pd.Series(np.arange(len(cal)), index=cal)
    i0, i1 = pos.reindex(o["date"]).to_numpy(), pos.reindex(o["next"]).to_numpy()
    o["m0"] = interpolate(cube[i0], o["x0"], o["tau0"], short_flat)
    o["m1"] = interpolate(cube[i1], o["x1"], o["tau1"], short_flat)
    o = o[np.isfinite(o["m0"]) & np.isfinite(o["m1"])]
    counts["no_mark"] = n - len(o)
    o = o.assign(dm=o["m1"] - o["m0"], dc=o["iv1"] - o["iv0"], g=o["m0"] - o["iv0"])
    for name, p in preds.items():
        pcube = surface_cube(p.reindex(o["next"]))
        o[f"f_{name}"] = interpolate(pcube, o["x0"], o["tau0"], short_flat) - o["m0"].to_numpy()
    counts["kept"] = len(o)
    return o.reset_index(drop=True), counts


def drop_large(frame: pd.DataFrame, limit: float = MAX_ABS_CHANGE) -> tuple[pd.DataFrame, int]:
    """Rows with ``|dc| <= limit`` and ``|dm| <= limit``, and the number excluded."""
    keep = (frame["dc"].abs() <= limit) & (frame["dm"].abs() <= limit)
    return frame[keep], int((~keep).sum())


# ---------------------------------------------------------------------------------------------
# Statistics from per-unit sums
# ---------------------------------------------------------------------------------------------

MOMENTS = [
    "n", "f", "m", "c", "g", "ff", "fm", "fc", "gg", "fg", "mg", "cg",
    "abs_m_f", "abs_m", "abs_c_f", "abs_c", "sf_m", "sf_c",
]  # fmt: skip


def unit_sums(frame: pd.DataFrame, f: str, unit: str = "unit") -> tuple[np.ndarray, np.ndarray]:
    """Units in chronological order and the ``(units, MOMENTS)`` matrix of sums over their rows.

    Rows with a missing ``f`` are left out. Units are ordered by their first ``date``.
    """
    d = frame[np.isfinite(frame[f])]
    fv, m, c, g = (d[k].to_numpy(dtype=float) for k in (f, "dm", "dc", "g"))
    sf = np.sign(fv)
    cols = [
        np.ones_like(fv), fv, m, c, g, fv * fv, fv * m, fv * c, g * g, fv * g, m * g, c * g,
        np.abs(m - fv), np.abs(m), np.abs(c - fv), np.abs(c), sf * m, sf * c,
    ]  # fmt: skip
    x = pd.DataFrame(np.column_stack(cols), columns=MOMENTS)
    x["unit"] = d[unit].to_numpy()
    first = d.groupby(unit)["date"].min().sort_values()
    sums = x.groupby("unit").sum().reindex(first.index)
    return first.index.to_numpy(), sums.to_numpy()


def statistics(s: np.ndarray) -> dict[str, np.ndarray]:
    """All estimands from summed moments ``s`` (``(..., MOMENTS)``); arrays broadcast over resamples."""
    s = np.asarray(s, dtype=float)
    v = {k: s[..., i] for i, k in enumerate(MOMENTS)}
    n = v["n"]

    def cov(ab, a, b):
        return (v[ab] - v[a] * v[b] / n) / (n - 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        var_f, var_g = cov("ff", "f", "f"), cov("gg", "g", "g")
        cfm, cfc = cov("fm", "f", "m"), cov("fc", "f", "c")
        cfg, cmg, ccg = cov("fg", "f", "g"), cov("mg", "m", "g"), cov("cg", "c", "g")
        b_fg = cfg / var_g
        return {
            "n": n,
            "beta_m": cfm / var_f,
            "beta_c": cfc / var_f,
            "R": cfc / cfm,
            "G_m": 1 - v["abs_m_f"] / v["abs_m"],
            "G_c": 1 - v["abs_c_f"] / v["abs_c"],
            "cap_m": v["sf_m"] / n,
            "cap_c": v["sf_c"] / n,
            "gap_m": cmg / var_g,
            "gap_c": ccg / var_g,
            "gap_f": b_fg,
            "R_orth": (cfc - b_fg * ccg) / (cfm - b_fg * cmg),
        }


def block_counts(n_units: int, block: int, n_boot: int = 10_000, seed: int = 0) -> np.ndarray:
    """``(n_boot, n_units)`` multiplicities of a moving-block bootstrap of ``n_units`` ordered units.

    Same draws as ``straddle_monthly.block_bootstrap_means``: ``ceil(n / block)`` blocks of
    ``block`` consecutive units, truncated to ``n_units`` units.
    """
    block = min(block, n_units)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_units // block)
    starts = rng.integers(0, n_units - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n_units]
    counts = np.zeros((n_boot, n_units), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_units), idx.ravel()), 1)
    return counts


def bootstrap(sums: np.ndarray, counts: np.ndarray, chunk: int = 1000) -> dict[str, np.ndarray]:
    """Resampled ``statistics`` for each row of ``counts`` (unit multiplicities)."""
    parts = []
    for i in range(0, len(counts), chunk):
        parts.append(counts[i : i + chunk].astype(float) @ sums)
    return statistics(np.vstack(parts))


def summarize(sums: np.ndarray, counts: np.ndarray) -> dict[str, dict[str, float]]:
    """Point estimate and 95 % percentile interval (NaN resamples ignored) of every estimand."""
    point = statistics(sums.sum(axis=0))
    boot = bootstrap(sums, counts)
    out = {}
    for k, v in point.items():
        b = boot[k][np.isfinite(boot[k])]
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
        out[k] = {"est": float(v), "lo": float(lo), "hi": float(hi), "nan_share": 1 - len(b) / len(boot[k])}
    return out


def read_r(beta_m: dict, r: dict) -> str:
    """Pre-registered reading of R, only when the 95 % interval of ``beta_m`` excludes zero."""
    if beta_m["lo"] <= 0 <= beta_m["hi"]:
        return "not interpretable (beta_m CI includes 0)"
    if r["lo"] > 0.5:
        label = "mostly real dynamics"
    elif r["hi"] < 0.5:
        label = "mostly mark noise"
    else:
        label = "mixed/indeterminate"
    if r["lo"] <= 1 <= r["hi"]:
        label += "; CI contains 1: no evidence of a noise component"
    return label
