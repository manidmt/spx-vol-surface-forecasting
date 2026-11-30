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
    """One row per entry day ``t``: the straddle to hold from ``t`` to the next trading day.

    Candidates are the (expiry, strike) pairs with both legs quoted on ``t`` and on the next day of
    ``calendar`` (by default, the dates of ``quotes``). Among them: the expiry nearest to ``t`` + 30
    days, then the strike nearest to the forward. Columns: ``exit``, ``expiry``, ``strike``, ``mid0``,
    ``mid1``, ``half0``, ``half1`` (sums of the legs' half-spreads), ``forward0``, ``forward1``,
    ``delta0``, ``vega0`` (per vol point), ``iv0``, ``iv1`` (mean of the legs' implied vols, %).
    """
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"]) & (quotes["iv"] > 0)]
    q = q.assign(mid=(q["bid"] + q["ask"]) / 2, half=(q["ask"] - q["bid"]) / 2)
    q = q.drop_duplicates(["date", "expiry", "strike", "kind"])
    wide = q.pivot(index=["date", "expiry", "strike"], columns="kind", values=["mid", "half", "iv"]).dropna()
    wide.columns = [f"{field}_{kind}" for field, kind in wide.columns]
    wide = wide.reset_index()
    calendar = pd.DatetimeIndex(sorted(q["date"].unique())) if calendar is None else calendar
    following = pd.Series(calendar[1:], index=calendar[:-1])
    wide["next"] = wide["date"].map(following)
    later = wide.rename(columns=lambda c: f"{c}_1" if c not in ("expiry", "strike") else c)
    pairs = wide.merge(later, left_on=["next", "expiry", "strike"], right_on=["date_1", "expiry", "strike"])
    if pairs.empty:
        return pd.DataFrame()
    pairs["forward0"] = pairs["strike"] + pairs["mid_C"] - pairs["mid_P"]
    pairs["forward1"] = pairs["strike"] + pairs["mid_C_1"] - pairs["mid_P_1"]
    target = (pairs["expiry"] - pairs["date"] - pd.Timedelta(days=30)).dt.days.abs()
    pairs = pairs.assign(target=target, distance=(pairs["strike"] - pairs["forward0"]).abs())
    best = pairs.sort_values(["date", "target", "distance", "strike"]).groupby("date").head(1)
    years = (best["expiry"] - best["date"]).dt.days.to_numpy() / 365.0
    call_delta, call_vega = _leg_greeks(best["forward0"], best["strike"], years, best["iv_C"] / 100)
    put_call_delta, put_vega = _leg_greeks(best["forward0"], best["strike"], years, best["iv_P"] / 100)
    out = pd.DataFrame(
        {
            "exit": best["next"].to_numpy(),
            "expiry": best["expiry"].to_numpy(),
            "strike": best["strike"].to_numpy(),
            "mid0": (best["mid_C"] + best["mid_P"]).to_numpy(),
            "mid1": (best["mid_C_1"] + best["mid_P_1"]).to_numpy(),
            "half0": (best["half_C"] + best["half_P"]).to_numpy(),
            "half1": (best["half_C_1"] + best["half_P_1"]).to_numpy(),
            "forward0": best["forward0"].to_numpy(),
            "forward1": best["forward1"].to_numpy(),
            "delta0": np.asarray(call_delta + put_call_delta - 1.0),  # put delta = call delta - 1
            "vega0": np.asarray(call_vega + put_vega),
            "iv0": ((best["iv_C"] + best["iv_P"]) / 2).to_numpy(),
            "iv1": ((best["iv_C_1"] + best["iv_P_1"]) / 2).to_numpy(),
        },
        index=pd.DatetimeIndex(best["date"].to_numpy(), name="entry"),
    )
    return out


def straddle_implied_vol(price: float, forward: float, strike: float, years: float) -> float:
    """The single Black volatility (%) that prices a straddle at ``price`` (zero rates); NaN if none."""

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
    share ``EXECUTIONS[execution]`` of the half-spread at entry and at exit.
    """
    share = EXECUTIONS[execution]
    position = position.reindex(trades.index).fillna(0.0)
    gross = trades["mid1"] - trades["mid0"] - trades["delta0"] * (trades["forward1"] - trades["forward0"])
    cost = share * (trades["half0"] + trades["half1"])
    return ((position * gross - position.abs() * cost) / trades["vega0"]).rename("pnl")
