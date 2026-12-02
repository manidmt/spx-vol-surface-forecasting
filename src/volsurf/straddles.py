"""One-day delta-hedged ATM straddle trades from SPXW quotes (bid, ask, mid implied vol at 17:00 ET).

For each entry day ``t`` the quotes hold, for one expiry about 30 days out, calls and puts at the
strikes that bracket the spot, on ``t`` and on the next trading day. The straddle at the strike
closest to the forward is bought or sold at ``t``, delta-hedged with the forward and closed at
``t+1``. The forward comes from put-call parity at that strike, ``K + C_mid - P_mid`` (discounting
is ignored over 30 days), so the option quotes and the hedge share the 17:00 clock.
"""

import numpy as np
import pandas as pd
from scipy import optimize, stats

from volsurf.dataset import VISIT2

QUOTES_PATH = VISIT2 / "straddle_history.csv"
EXECUTIONS = {"mid": 0.0, "half": 0.5, "full": 1.0}  # share of the half-spread paid at entry and exit
TRADE_COLUMNS = [
    "exit",
    "expiry",
    "strike",
    "mid0",
    "mid1",
    "half0",
    "half1",
    "forward0",
    "forward1",
    "delta0",
    "vega0",
    "iv0",
    "iv1",
    "missing_exit",
]


def load_quotes(path=QUOTES_PATH) -> pd.DataFrame:
    """Quotes: ``entry`` (day t), ``date``, ``expiry``, ``kind``, ``strike``, ``bid``, ``ask``, ``iv`` (%)."""
    raw = pd.read_csv(path, parse_dates=["date"])
    parts = raw["ticker"].str.extract(r"SPXW US (\d\d/\d\d/\d\d) ([CP])(\d+(?:\.\d+)?) Index")
    return pd.DataFrame(
        {
            "entry": pd.to_datetime(raw["start"].astype(str), format="%Y%m%d"),
            "date": raw["date"],
            "expiry": pd.to_datetime(parts[0], format="%m/%d/%y"),
            "kind": parts[1],
            "strike": parts[2].astype(float),
            "bid": raw["PX_BID"],
            "ask": raw["PX_ASK"],
            "iv": raw["IVOL_MID"],
        }
    )


def _leg_greeks(forward, strike, years, vol):
    """Black-Scholes d1, call delta and vega per vol point on the forward (zero rates)."""
    sqrt_t = np.sqrt(years)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * years) / (vol * sqrt_t)
    return stats.norm.cdf(d1), forward * stats.norm.pdf(d1) * sqrt_t / 100.0


def straddle_trades(quotes: pd.DataFrame, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """One row per entry day ``t``: the straddle selected ex ante on ``t`` and held to the next session.

    Selection uses only valid quotes on day ``t`` (both legs with ``bid > 0``, ``ask > bid``,
    ``iv > 0``): the expiry nearest to ``t`` + 30 days, then the strike nearest to the parity
    forward on ``t``. Exit quotes for that exact ``(expiry, strike)`` are then left-joined from the
    next trading day in ``calendar`` (by default, the observed dates of ``quotes``) without
    replacement. Days whose next session lies outside ``calendar`` or beyond the last quote date
    are not entered (avoiding a fake entry at the terminal horizon). When the chosen contract lacks
    both valid legs on ``exit``, the row is preserved on the calendar with ``missing_exit = True``
    and NaN exit fields. Columns: ``exit``, ``expiry``, ``strike``, ``mid0``, ``mid1``, ``half0``,
    ``half1`` (sums of the legs' half-spreads), ``forward0``, ``forward1``, ``delta0``, ``vega0``
    (per vol point), ``iv0``, ``iv1`` (mean of the legs' implied vols, %), ``missing_exit``.
    """
    empty = pd.DataFrame(columns=TRADE_COLUMNS, index=pd.DatetimeIndex([], name="entry"))
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"]) & (quotes["iv"] > 0)]
    if q.empty or not {"C", "P"}.issubset(q["kind"].unique()):
        return empty
    q = q.assign(mid=(q["bid"] + q["ask"]) / 2, half=(q["ask"] - q["bid"]) / 2)
    q = q.drop_duplicates(["date", "expiry", "strike", "kind"])
    wide = q.pivot(index=["date", "expiry", "strike"], columns="kind", values=["mid", "half", "iv"]).dropna()
    if wide.empty:
        return empty
    wide.columns = [f"{field}_{kind}" for field, kind in wide.columns]
    wide = wide.reset_index()
    calendar = pd.DatetimeIndex(sorted(quotes["date"].unique())) if calendar is None else calendar
    if len(calendar) < 2:
        return empty
    following = pd.Series(calendar[1:], index=calendar[:-1])
    horizon = quotes["date"].max()
    wide["next"] = wide["date"].map(following)
    entries = wide[wide["next"].notna() & (wide["next"] <= horizon)].copy()
    if entries.empty:
        return empty
    entries["forward0"] = entries["strike"] + entries["mid_C"] - entries["mid_P"]
    target = (entries["expiry"] - entries["date"] - pd.Timedelta(days=30)).dt.days.abs()
    entries = entries.assign(target=target, distance=(entries["strike"] - entries["forward0"]).abs())
    best = entries.sort_values(["date", "target", "distance", "strike"]).groupby("date").head(1)
    later = wide.drop(columns="next").rename(
        columns=lambda c: f"{c}_1" if c not in ("expiry", "strike") else c
    )
    joined = best.merge(
        later, left_on=["next", "expiry", "strike"], right_on=["date_1", "expiry", "strike"], how="left"
    )
    joined["forward1"] = joined["strike"] + joined["mid_C_1"] - joined["mid_P_1"]
    years = (joined["expiry"] - joined["date"]).dt.days.to_numpy() / 365.0
    call_delta, call_vega = _leg_greeks(joined["forward0"], joined["strike"], years, joined["iv_C"] / 100)
    put_call_delta, put_vega = _leg_greeks(joined["forward0"], joined["strike"], years, joined["iv_P"] / 100)
    out = pd.DataFrame(
        {
            "exit": joined["next"].to_numpy(),
            "expiry": joined["expiry"].to_numpy(),
            "strike": joined["strike"].to_numpy(),
            "mid0": (joined["mid_C"] + joined["mid_P"]).to_numpy(),
            "mid1": (joined["mid_C_1"] + joined["mid_P_1"]).to_numpy(),
            "half0": (joined["half_C"] + joined["half_P"]).to_numpy(),
            "half1": (joined["half_C_1"] + joined["half_P_1"]).to_numpy(),
            "forward0": joined["forward0"].to_numpy(),
            "forward1": joined["forward1"].to_numpy(),
            "delta0": np.asarray(call_delta + put_call_delta - 1.0),  # put delta = call delta - 1
            "vega0": np.asarray(call_vega + put_vega),
            "iv0": ((joined["iv_C"] + joined["iv_P"]) / 2).to_numpy(),
            "iv1": ((joined["iv_C_1"] + joined["iv_P_1"]) / 2).to_numpy(),
            "missing_exit": joined["date_1"].isna().to_numpy(dtype=bool),
        },
        index=pd.DatetimeIndex(joined["date"].to_numpy(), name="entry"),
    )
    return out.sort_index()


def straddle_implied_vol(price: float, forward: float, strike: float, years: float) -> float:
    """The single Black volatility (%) that prices a straddle at ``price`` (zero rates); NaN if none."""
    if not np.isfinite([price, forward, strike, years]).all() or years <= 0 or forward <= 0 or strike <= 0:
        return float("nan")

    def error(vol: float) -> float:
        sd = vol * np.sqrt(years)
        d1 = (np.log(forward / strike) + 0.5 * sd**2) / sd
        call = forward * stats.norm.cdf(d1) - strike * stats.norm.cdf(d1 - sd)
        return 2 * call - forward + strike - price

    try:
        return 100 * optimize.brentq(error, 1e-4, 5.0)
    except ValueError:
        return float("nan")


def quote_implied_vols(trades: pd.DataFrame) -> pd.DataFrame:
    """Implied vols (%) of the straddle mids at entry and exit, on the quotes' own clock.

    Unlike ``iv0``/``iv1`` (Bloomberg's IVOL_MID, a snapshot a few minutes before the close), these
    come from the bid/ask mids and the parity forward of the same quotes. Columns ``qiv0``, ``qiv1``.
    """
    years0 = (trades["expiry"] - trades.index).dt.days / 365.0
    years1 = (trades["expiry"] - trades["exit"]).dt.days / 365.0
    qiv0 = [
        straddle_implied_vol(*row)
        for row in zip(trades["mid0"], trades["forward0"], trades["strike"], years0, strict=True)
    ]
    qiv1 = [
        straddle_implied_vol(*row)
        for row in zip(trades["mid1"], trades["forward1"], trades["strike"], years1, strict=True)
    ]
    return pd.DataFrame({"qiv0": qiv0, "qiv1": qiv1}, index=trades.index)


def straddle_pnl(trades: pd.DataFrame, position: pd.Series, execution: str = "full") -> pd.Series:
    """Daily P&L in vol points of ``position`` (sign: +1 long, -1 short, 0 flat) units of entry vega.

    Gross P&L of one long straddle: ``mid1 - mid0 - delta0 * (forward1 - forward0)``. Costs: the
    share ``EXECUTIONS[execution]`` of the half-spread at entry and at exit. Days with a missing
    exit return NaN regardless of position or execution so they are excluded from denominators.
    """
    share = EXECUTIONS[execution]
    position = position.reindex(trades.index).fillna(0.0)
    gross = trades["mid1"] - trades["mid0"] - trades["delta0"] * (trades["forward1"] - trades["forward0"])
    cost = 0.0 if share == 0 else share * (trades["half0"] + trades["half1"])
    pnl = (position * gross - position.abs() * cost) / trades["vega0"]
    if "missing_exit" in trades.columns:
        pnl = pnl.where(~trades["missing_exit"])
    return pnl.rename("pnl")
