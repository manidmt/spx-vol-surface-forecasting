"""Monthly-held delta-hedged ATM straddle driven by the surface forecast (pre-registered 2026-12-13).

Construction (identical for every market and tenor):

1. Roll dates: the first session of each calendar month in the market calendar (dates with a
   valid option quote of that underlying).
2. Expiry at ``t``: among standard monthly expiries with a valid call and put at some strike on
   ``t``, the one whose calendar days to expiry is closest to the target, inside the window; ties
   go to the earlier expiry.
3. Strike: among strikes of that expiry with valid call and put on ``t``, the one closest to the
   index close; ties go to the lower strike.
4. Holding: the same call and put are closed at the next roll date, or one session later when a
   leg lacks a valid quote; otherwise the roll is dropped.
5. Valuation on every day with both legs valid: mids, put-call parity forward at the strike,
   Black-76 implied vol per leg (bisection, calendar days / 365), straddle delta in forward
   contracts and vega per vol point.
6. Frictionless delta hedge: ``-delta_d`` forwards held from each valid day to the next, P&L
   ``-delta_d * (F_d' - F_d) * exp(-r * tau_d')``.
7. Long-straddle P&L ``G`` = change of the straddle mid + hedge P&L, in vol points
   ``g = G / vega_entry``; crossing cost ``c`` = half-spreads of both legs at entry and exit over
   ``vega_entry``. Net per roll for position ``s``: ``s * g - |s| * c``.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from volsurf.data import HOLDOUT_START

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "bloomberg"
VISIT2 = RAW / "visita2_2026-11-28" / "parsed"
SERIES = RAW / "series" / "series_px_last_long.csv"


@dataclass(frozen=True)
class Tenor:
    target: int  # calendar days
    lo: int
    hi: int
    node: tuple[str, float]


TENORS = {
    "3M": Tenor(91, 56, 135, ("3MTH", 100.0)),
    "6M": Tenor(182, 134, 240, ("6MTH", 100.0)),
}

# ---------------------------------------------------------------------------------------------
# Quotes, calendar and contract selection
# ---------------------------------------------------------------------------------------------


def valid_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """Valid quotes (bid > 0, ask > 0, ask >= bid), one row per (ticker, date), with mid and half.

    Duplicated (ticker, date) rows across workbooks are the same Bloomberg value: the first is kept.
    """
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > 0) & (quotes["ask"] >= quotes["bid"])]
    q = q.drop_duplicates(["ticker", "date"]).copy()
    q["mid"] = (q["bid"] + q["ask"]) / 2
    q["half"] = (q["ask"] - q["bid"]) / 2
    return q.reset_index(drop=True)


def duplicate_conflicts(quotes: pd.DataFrame) -> int:
    """Number of valid (ticker, date) pairs quoted more than once with different bid or ask."""
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > 0) & (quotes["ask"] >= quotes["bid"])]
    g = q.groupby(["ticker", "date"])[["bid", "ask"]].nunique()
    return int(((g["bid"] > 1) | (g["ask"] > 1)).sum())


def is_standard_expiry(expiry: pd.Timestamp) -> bool:
    """Third Friday of the month, the Saturday after it (old tickers) or the Thursday before it."""
    first = pd.Timestamp(expiry.year, expiry.month, 1)
    third_friday = first + pd.Timedelta(days=(4 - first.dayofweek) % 7 + 14)
    return (expiry - third_friday).days in (-1, 0, 1)


def roll_dates(calendar: pd.DatetimeIndex, first: str, last: str) -> pd.DatetimeIndex:
    """First session of each calendar month of ``calendar`` with month in [first, last] (``YYYY-MM``)."""
    cal = pd.DatetimeIndex(sorted(set(calendar)))
    months = cal.to_period("M")
    firsts = pd.Series(cal, index=months).groupby(level=0).min()
    keep = (firsts.index >= pd.Period(first, "M")) & (firsts.index <= pd.Period(last, "M"))
    return pd.DatetimeIndex(firsts[keep].to_numpy())


def select_contract(
    chain: pd.DataFrame, date: pd.Timestamp, close: float, tenor: Tenor
) -> tuple[pd.Timestamp, float] | None:
    """``(expiry, strike)`` chosen on ``date`` from valid quotes ``chain`` (expiry, strike, cp, date).

    Expiry: standard, with a valid call and put at some strike on ``date``, calendar days to
    expiry in ``[tenor.lo, tenor.hi]`` and closest to ``tenor.target`` (ties: earlier). Strike:
    closest to ``close`` among those with valid call and put (ties: lower). None if no candidate.
    """
    day = chain[chain["date"] == date]
    if day.empty or not np.isfinite(close):
        return None
    sides = day.groupby(["expiry", "strike"])["cp"].agg(lambda s: {"C", "P"} <= set(s))
    pairs = sides[sides].index.to_frame(index=False)
    if pairs.empty:
        return None
    pairs = pairs[pairs["expiry"].map(is_standard_expiry)]
    dte = (pairs["expiry"] - date).dt.days
    pairs = pairs[(dte >= tenor.lo) & (dte <= tenor.hi)]
    if pairs.empty:
        return None
    expiries = pd.Series(pairs["expiry"].unique())
    gap = ((expiries - date).dt.days - tenor.target).abs()
    expiry = expiries[gap == gap.min()].min()
    strikes = pairs.loc[pairs["expiry"] == expiry, "strike"]
    dist = (strikes - close).abs()
    return pd.Timestamp(expiry), float(strikes[dist == dist.min()].min())


def choose_exit(
    valid_days: pd.DatetimeIndex, calendar: pd.DatetimeIndex, next_roll: pd.Timestamp
) -> tuple[pd.Timestamp | None, int]:
    """Exit date and shift: ``next_roll`` (0) if both legs are valid there, else the next session (1).

    ``valid_days`` are the dates on which both legs have valid quotes. ``(None, -1)`` if neither.
    """
    if next_roll in valid_days:
        return next_roll, 0
    later = calendar[calendar > next_roll]
    if len(later) and later[0] in valid_days:
        return later[0], 1
    return None, -1


# ---------------------------------------------------------------------------------------------
# Black-76
# ---------------------------------------------------------------------------------------------


def parity_forward(strike, call, put, rate, tau):
    """Forward from put-call parity at ``strike``: ``K + exp(r tau) (C - P)``."""
    return strike + np.exp(rate * tau) * (call - put)


def _d1(forward, strike, tau, vol):
    sd = vol * np.sqrt(tau)
    return (np.log(forward / strike) + 0.5 * sd**2) / sd


def black76_price(forward, strike, tau, rate, vol, cp):
    """Black-76 price of a call (``cp='C'``) or put (``'P'``); arrays broadcast."""
    d1 = _d1(forward, strike, tau, vol)
    d2 = d1 - vol * np.sqrt(tau)
    disc = np.exp(-rate * tau)
    call = disc * (forward * stats.norm.cdf(d1) - strike * stats.norm.cdf(d2))
    put = disc * (strike * stats.norm.cdf(-d2) - forward * stats.norm.cdf(-d1))
    return np.where(np.asarray(cp) == "C", call, put)


def black76_iv(price, forward, strike, tau, rate, cp, lo=1e-6, hi=5.0, iters=200):
    """Black-76 implied vol (decimal) by bisection; NaN when the price is outside the bracket."""
    price, forward, strike, tau, rate = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (price, forward, strike, tau, rate))
    )
    cp = np.broadcast_to(np.asarray(cp), price.shape)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    ok = np.isfinite(price) & np.isfinite(forward) & (forward > 0) & (strike > 0) & (tau > 0)
    pa = black76_price(forward, strike, tau, rate, a, cp)
    pb = black76_price(forward, strike, tau, rate, b, cp)
    ok &= (price >= pa) & (price <= pb)
    for _ in range(iters):
        m = 0.5 * (a + b)
        above = black76_price(forward, strike, tau, rate, m, cp) > price
        b = np.where(above, m, b)
        a = np.where(above, a, m)
    out = 0.5 * (a + b)
    return np.where(ok, out, np.nan)


def black76_delta(forward, strike, tau, vol, cp):
    """Delta in forward contracts (hedge ratio on the forward): ``N(d1)`` call, ``N(d1) - 1`` put."""
    n1 = stats.norm.cdf(_d1(forward, strike, tau, vol))
    return np.where(np.asarray(cp) == "C", n1, n1 - 1.0)


def black76_vega(forward, strike, tau, rate, vol):
    """Black-76 vega per vol point (price change for +0.01 of vol)."""
    return (
        np.exp(-rate * tau) * forward * stats.norm.pdf(_d1(forward, strike, tau, vol)) * np.sqrt(tau) * 0.01
    )


# ---------------------------------------------------------------------------------------------
# One roll
# ---------------------------------------------------------------------------------------------


def value_path(legs: pd.DataFrame, rate: pd.Series, expiry: pd.Timestamp, strike: float) -> pd.DataFrame:
    """Daily valuation of the straddle on the days where both legs are valid.

    ``legs`` is indexed by date with ``mid_C``, ``mid_P``, ``half_C``, ``half_P`` (only days with
    both legs valid); ``rate`` is the continuous rate (decimal) on those dates. Adds ``tau``,
    ``r``, ``F``, ``iv_C``, ``iv_P``, ``iv`` (mean of the legs, vol points), ``delta`` and ``vega``.
    """
    p = legs.copy()
    p["tau"] = (expiry - p.index).days.to_numpy() / 365.0
    p["r"] = rate.reindex(p.index).to_numpy()
    p["F"] = parity_forward(strike, p["mid_C"], p["mid_P"], p["r"], p["tau"])
    p["iv_C"] = black76_iv(p["mid_C"], p["F"], strike, p["tau"], p["r"], "C")
    p["iv_P"] = black76_iv(p["mid_P"], p["F"], strike, p["tau"], p["r"], "P")
    p["iv"] = 100 * (p["iv_C"] + p["iv_P"]) / 2
    p["delta"] = black76_delta(p["F"], strike, p["tau"], p["iv_C"], "C") + black76_delta(
        p["F"], strike, p["tau"], p["iv_P"], "P"
    )
    p["vega"] = black76_vega(p["F"], strike, p["tau"], p["r"], p["iv_C"]) + black76_vega(
        p["F"], strike, p["tau"], p["r"], p["iv_P"]
    )
    return p


def hedge_pnl(path: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Total P&L of holding ``-delta_d`` forwards from each valid day to the next, and the deltas held.

    A day whose delta is not finite (failed inversion) carries the previous delta (no rebalance).
    Returns ``(pnl, held)`` where ``held[k]`` is the delta held from row k to row k+1.
    """
    held = pd.Series(path["delta"].to_numpy()).ffill().to_numpy()[:-1]
    f = path["F"].to_numpy()
    disc = np.exp(-path["r"].to_numpy()[1:] * path["tau"].to_numpy()[1:])
    return float(np.sum(-held * np.diff(f) * disc)), held


def hedge_trades(held: np.ndarray) -> np.ndarray:
    """Absolute forward contracts traded on each valid day: open, rebalances and the final unwind."""
    return np.abs(np.diff(np.concatenate([[0.0], held, [0.0]])))


def roll_result(path: pd.DataFrame, futures_half: pd.Series | None = None) -> dict:
    """Per-roll quantities of a long straddle from its valuation ``path`` (entry first, exit last)."""
    entry, exit_ = path.iloc[0], path.iloc[-1]
    nu = float(entry["vega"])
    price0 = entry["mid_C"] + entry["mid_P"]
    price1 = exit_["mid_C"] + exit_["mid_P"]
    hedge, held = hedge_pnl(path)
    gross = price1 - price0 + hedge
    out = {
        "vega0": nu,
        "iv0": float(entry["iv"]),
        "iv1": float(exit_["iv"]),
        "F0": float(entry["F"]),
        "price0": float(price0),
        "G": float(gross),
        "g": float(gross / nu),
        "c": float((entry["half_C"] + entry["half_P"] + exit_["half_C"] + exit_["half_P"]) / nu),
        "unhedged": float((price1 - price0) / nu),
        "vega_part": float(exit_["iv"] - entry["iv"]),
        "n_valid": len(path),
        "carried": int((~np.isfinite(path["delta"].to_numpy()[:-1])).sum()),
    }
    if futures_half is not None:
        half = asof_fill(futures_half, path.index, tolerance_days=7).to_numpy()
        out["hedge_cost"] = float(np.nansum(hedge_trades(held) * half) / nu)
    return out


# ---------------------------------------------------------------------------------------------
# All rolls of one market and tenor
# ---------------------------------------------------------------------------------------------


def legs_frame(chain: pd.DataFrame, expiry: pd.Timestamp, strike: float, start, end) -> pd.DataFrame:
    """Dates in [start, end] with both legs valid: ``mid_C``, ``mid_P``, ``half_C``, ``half_P``."""
    leg = chain[
        (chain["expiry"] == expiry)
        & (chain["strike"] == strike)
        & (chain["date"] >= start)
        & (chain["date"] <= end)
    ]
    wide = leg.pivot_table(index="date", columns="cp", values=["mid", "half"], aggfunc="first")
    if wide.empty or "C" not in wide["mid"] or "P" not in wide["mid"]:
        return pd.DataFrame(columns=["mid_C", "mid_P", "half_C", "half_P"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    return wide[["mid_C", "mid_P", "half_C", "half_P"]].dropna().sort_index()


def build_rolls(
    chain: pd.DataFrame,
    close: pd.Series,
    rate: pd.Series,
    tenor: Tenor,
    first: str,
    last: str,
    futures_half: pd.Series | None = None,
) -> pd.DataFrame:
    """One row per roll date: contract, exit, status and the ``roll_result`` fields when ``ok``.

    ``chain``: valid quotes of one underlying (``valid_quotes`` + ``option_frame`` columns).
    Statuses: ``ok``, ``no_close``, ``no_contract``, ``no_exit``, ``no_rate``, ``no_vega``.
    The last roll date of the calendar inside [first, last] needs a following roll date in the
    calendar to have an exit; without one it is ``no_exit``.
    """
    calendar = pd.DatetimeIndex(sorted(chain["date"].unique()))
    all_rolls = roll_dates(calendar, "1900-01", "2100-12")
    rolls = roll_dates(calendar, first, last)
    rows = []
    for t in rolls:
        row = {"entry": t}
        later = all_rolls[all_rolls > t]
        nxt = later[0] if len(later) else None
        s_t = close.get(t, np.nan)
        row["close"] = s_t
        if not np.isfinite(s_t):
            rows.append({**row, "status": "no_close"})
            continue
        pick = select_contract(chain, t, s_t, tenor)
        if pick is None:
            rows.append({**row, "status": "no_contract"})
            continue
        expiry, strike = pick
        row.update(expiry=expiry, strike=strike, dte=(expiry - t).days)
        if nxt is None:
            rows.append({**row, "status": "no_exit"})
            continue
        horizon = calendar[calendar > nxt]
        end = horizon[0] if len(horizon) else nxt
        legs = legs_frame(chain, expiry, strike, t, end)
        exit_, shift = choose_exit(legs.index, calendar, nxt)
        row.update(next_roll=nxt, exit=exit_, exit_shift=shift)
        if exit_ is None:
            rows.append({**row, "status": "no_exit"})
            continue
        legs = legs.loc[t:exit_]
        r = rate.reindex(legs.index)
        if r.isna().any():
            rows.append({**row, "status": "no_rate"})
            continue
        path = value_path(legs, r, expiry, strike)
        if not np.isfinite(path["vega"].iloc[0]) or path["vega"].iloc[0] <= 0:
            rows.append({**row, "status": "no_vega"})
            continue
        rows.append({**row, "status": "ok", **roll_result(path, futures_half)})
    return pd.DataFrame(rows).set_index("entry")


# ---------------------------------------------------------------------------------------------
# Signals, P&L and inference
# ---------------------------------------------------------------------------------------------


def forecast_signal(preds: pd.DataFrame, actual: pd.DataFrame, node: tuple) -> pd.Series:
    """``f_t``: the saved prediction for the next date of ``actual`` minus the actual level at ``t``."""
    return preds[node].reindex(actual.index).shift(-1) - actual[node]


def median_reversion_signal(actual: pd.DataFrame, node: tuple, window: int = 252) -> pd.Series:
    """Median of the last ``window`` sessions' mark (today included) minus today's mark."""
    z = actual[node]
    return z.rolling(window, min_periods=window).median() - z


def reversal_signal(actual: pd.DataFrame, node: tuple) -> pd.Series:
    """Minus today's change of the mark."""
    return -actual[node].diff()


def positions(signal: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """``sign(signal)`` on ``dates``; 0 (no trade) where the signal is zero or missing."""
    return np.sign(signal.reindex(dates)).fillna(0.0)


def net_pnl(rolls: pd.DataFrame, s: pd.Series, cost: str = "c") -> pd.Series:
    """``s * g - |s| * cost`` on rolls with status ``ok`` (NaN elsewhere); 0 when ``s == 0``."""
    s = s.reindex(rolls.index).fillna(0.0)
    out = s * rolls["g"] - s.abs() * rolls[cost]
    return out.where(rolls["status"] == "ok")


def block_bootstrap_means(x, block: int = 3, n_boot: int = 10_000, seed: int = 0) -> np.ndarray:
    """Means of moving-block bootstrap resamples of ``x`` (blocks of ``block`` consecutive values)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return x[idx].mean(axis=1)


def bootstrap_test(x, block: int = 3, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean, two-sided 95 % percentile CI and one-sided p (share of resampled means <= 0)."""
    x = pd.Series(x).dropna().to_numpy()
    means = block_bootstrap_means(x, block, n_boot, seed)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "p": float((means <= 0).mean()),
    }


def holm(p: pd.Series) -> pd.Series:
    """Holm-adjusted p-values."""
    return pd.Series(multipletests(p.to_numpy(), method="holm")[1], index=p.index)


def verdict(lo: float, hi: float, p_adj: float) -> str:
    """Confirmed (lo > 0 and p < 0.05), rejected (hi < 0) or not confirmed."""
    if lo > 0 and p_adj < 0.05:
        return "confirmed"
    if hi < 0:
        return "rejected"
    return "not confirmed"


# ---------------------------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------------------------

FUTURE = re.compile(r"^(?P<root>[A-Z]+?)(?P<m>[FGHJKMNQUVXZ])(?P<y>\d{1,2}) Index$")
MONTHS = "FGHJKMNQUVXZ"


def _before_holdout(s: pd.Series) -> pd.Series:
    return s[s.index < HOLDOUT_START]


def load_close(market: str, bands: pd.DataFrame | None = None) -> pd.Series:
    """Index close (PX_LAST) before the hold-out: SPX, NDX, RUT, SX5E from visit 2, DAX from visit 3."""
    if market == "SPX":
        df = pd.read_csv(VISIT2 / "new_SPX_OHLCV.csv", parse_dates=["date"])
    elif market in ("NDX", "RUT", "SX5E"):
        df = pd.read_csv(VISIT2 / "new_Otros_indices.csv", parse_dates=["date"])
        df = df[df["ticker"] == f"{market} Index"]
    elif market == "DAX":
        b = bands[(bands["ticker"] == "DAX Index") & (bands["field"] == "PX_LAST")]
        df = b.rename(columns={"value": "PX_LAST"})
    else:
        raise ValueError(f"unknown market {market!r}")
    s = df.drop_duplicates("date").set_index("date")["PX_LAST"].sort_index()
    return _before_holdout(s.astype(float))


def load_rate(
    currency: str, bands: pd.DataFrame, dates: pd.DatetimeIndex, tolerance_days: int = 5
) -> pd.Series:
    """Continuous rate (quoted yield / 100) on ``dates``, forward-filled at most ``tolerance_days``.

    USD: ``USGG3M Index`` (visit-3 band to 2018, the series file from 2019). EUR: ``ESTRON Index``.
    """
    if currency == "USD":
        b = bands[(bands["ticker"] == "USGG3M Index") & (bands["field"] == "PX_LAST")]
        early = b.drop_duplicates("date").set_index("date")["value"]
        early = early[early.index < "2019-01-01"]
        s = pd.read_csv(SERIES, parse_dates=["date"])
        s = s[s["ticker"] == "USGG3M Index"].set_index("date")["px_last"]
        late = s[s.index >= "2019-01-01"]
        raw = pd.concat([early, late])
    elif currency == "EUR":
        b = bands[(bands["ticker"] == "ESTRON Index") & (bands["field"] == "PX_LAST")]
        raw = b.drop_duplicates("date").set_index("date")["value"]
    else:
        raise ValueError(f"unknown currency {currency!r}")
    raw = _before_holdout(raw.sort_index().astype(float) / 100.0).dropna()
    return asof_fill(raw, dates, tolerance_days)


def asof_fill(series: pd.Series, dates: pd.DatetimeIndex, tolerance_days: int) -> pd.Series:
    """Last value of ``series`` dated on or before each date, at most ``tolerance_days`` old; else NaN."""
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).sort_values()})
    right = series.rename("v").rename_axis("date").reset_index().sort_values("date")
    m = pd.merge_asof(left, right, on="date", tolerance=pd.Timedelta(days=tolerance_days))
    return m.set_index("date")["v"]


def future_month(ticker: str) -> tuple[str, int, int] | None:
    """``(root, year, month)`` of a futures ticker with a one- or two-digit year (``ESZ6`` = 2026)."""
    m = FUTURE.match(ticker)
    if not m:
        return None
    y = int(m["y"])
    year = 2000 + y if len(m["y"]) == 2 else 2020 + y
    return m["root"], year, MONTHS.index(m["m"]) + 1


def front_future_half_spread(bands: pd.DataFrame, root: str = "ES") -> pd.Series:
    """Half bid/ask spread of the nearest quarterly contract of ``root`` with a valid quote each day."""
    b = bands[bands["field"].isin(["PX_BID", "PX_ASK"])]
    info = {t: future_month(t) for t in b["ticker"].unique()}
    keep = [t for t, v in info.items() if v is not None and v[0] == root]
    b = b[b["ticker"].isin(keep)]
    w = b.pivot_table(
        index=["date", "ticker"], columns="field", values="value", aggfunc="first"
    ).reset_index()
    w = w[(w["PX_BID"] > 0) & (w["PX_ASK"] >= w["PX_BID"])]
    w["order"] = w["ticker"].map(lambda t: info[t][1] * 12 + info[t][2])
    front = w.sort_values(["date", "order"]).groupby("date").head(1)
    return _before_holdout(front.set_index("date").eval("(PX_ASK - PX_BID) / 2").sort_index())
