"""Economic significance of surface forecasts: a stylised one-day vega trade and its break-even cost.

At the close of ``t-1`` the forecast change of a grid point is ``f_t = forecast_t - actual_{t-1}``.
The trade holds ``sign(f_t)`` units of vega over day ``t`` (or nothing when the signal is filtered
out), so its P&L in vol points is ``position_t * (actual_t - actual_{t-1})``. Gamma, theta and the
volatility risk premium are left out: the trade isolates the information in the forecast. A cost of
``c`` vol points per unit of vega traded costs ``c * |position_t - position_{t-1}|`` a day, so the
break-even cost is the total P&L divided by the total turnover.
"""

import numpy as np
import pandas as pd
from scipy import stats

from volsurf.diagnostics import newey_west_variance


def forecast_change(preds: pd.DataFrame, actual: pd.DataFrame, point: tuple) -> pd.Series:
    """``f_t``: the forecast for ``t`` minus the actual level of the previous date of ``actual``."""
    previous = actual[point].shift(1).reindex(preds.index)
    return (preds[point] - previous).rename("forecast_change")


def realised_change(actual: pd.DataFrame, point: tuple, index: pd.DatetimeIndex) -> pd.Series:
    """``actual_t - actual_{t-1}`` (previous date of ``actual``) on the days of ``index``."""
    return actual[point].diff().reindex(index).rename("realised_change")


def positions(f: pd.Series, quantile: float = 0.0, window: int = 252) -> pd.Series:
    """``sign(f)``, kept only when ``|f|`` exceeds the ``quantile`` of the previous ``window`` values.

    The threshold uses the earlier forecasts only (ex ante); with ``quantile = 0`` every day trades.
    Days before ``window`` earlier forecasts exist do not trade when ``quantile > 0``.
    """
    if not 0 <= quantile < 1:
        raise ValueError("quantile must be in [0, 1)")
    position = np.sign(f)
    if quantile > 0:
        threshold = f.abs().rolling(window, min_periods=window).quantile(quantile).shift(1)
        position = position.where(f.abs() > threshold, 0.0)
    return position.rename("position")


def trade_summary(f: pd.Series, realised: pd.Series, quantile: float = 0.0, window: int = 252) -> dict:
    """Hit rate, mean daily P&L (vol points) with its Newey-West t, turnover and break-even cost.

    Only days with a finite signal and a finite realised change count; the position is flat on the
    others. Turnover is computed on the complete calendar so flattening on a missing day and
    re-entering afterwards is counted. The hit rate is over the days with a position.
    """
    f, realised = f.astype(float).align(realised.astype(float), join="outer")
    ok = np.isfinite(f) & np.isfinite(realised)
    signal_position = positions(f[np.isfinite(f)], quantile, window).reindex(f.index)
    full_position = signal_position.where(ok, 0.0)
    turnover = full_position.diff().abs().fillna(full_position.abs())
    position = full_position[ok]
    realised_ok = realised[ok]
    pnl = position * realised_ok
    trading = position != 0
    missing = int((~ok).sum())
    if pnl.empty:
        return {
            "days": 0,
            "missing": missing,
            "trading_days": 0,
            "hit_rate": float("nan"),
            "mean_pnl": float("nan"),
            "t_nw": float("nan"),
            "p_nw": float("nan"),
            "turnover_per_day": float("nan"),
            "break_even": float("nan"),
        }
    total_turnover = float(turnover.sum())
    var = newey_west_variance(pnl.to_numpy()) / len(pnl)
    t = float(pnl.mean() / np.sqrt(var)) if var > 0 else float("nan")
    hit_rate = (
        float((np.sign(realised_ok[trading]) == position[trading]).mean()) if trading.any() else float("nan")
    )
    return {
        "days": int(len(pnl)),
        "missing": missing,
        "trading_days": int(trading.sum()),
        "hit_rate": hit_rate,
        "mean_pnl": float(pnl.mean()),
        "t_nw": t,
        "p_nw": float(2 * stats.norm.sf(abs(t))),
        "turnover_per_day": float(total_turnover / len(pnl)),
        "break_even": float(pnl.sum() / total_turnover) if total_turnover > 0 else float("nan"),
    }


def bs_vega(spot, strike, years, vol) -> np.ndarray:
    """Black-Scholes vega per vol point (price change for +0.01 of volatility), zero rates and dividends."""
    spot, strike, years, vol = (np.asarray(x, dtype=float) for x in (spot, strike, years, vol))
    sqrt_t = np.sqrt(years)
    d1 = (np.log(spot / strike) + 0.5 * vol**2 * years) / (vol * sqrt_t)
    return spot * stats.norm.pdf(d1) * sqrt_t / 100.0


def sizing_score(f: pd.Series, window: int = 252) -> pd.Series:
    """Ex-ante z-score of the signal: ``(f_t - m_t) / s_t`` with the previous ``window`` values only."""
    previous = f.rolling(window, min_periods=window)
    return ((f - previous.mean().shift(1)) / previous.std().shift(1)).rename("z")


def book_pnl(
    gross: pd.Series, w: pd.Series, cost: pd.Series, execution_share: float = 1.0, roll_days: int = 21
) -> pd.Series:
    """Net daily P&L (vol points) of a book short ``w_t`` units of vega in a long position earning ``gross``.

    Costs, with ``cost`` the half-spread in vol points and ``execution_share`` the share of it paid:
    rebalancing ``|w_t - w_{t-1}|`` (the book starts flat) and rolling, a round trip of the whole
    position every ``roll_days`` days, ``2 * w_t / roll_days``. Rebalancing is computed on the full
    index of ``gross`` to preserve calendar alignment; unavailable ``gross`` observations return NaN
    so neither their missing return nor their costs enter downstream denominators.
    """
    w = w.reindex(gross.index).fillna(0.0)
    cost = cost.reindex(gross.index)
    turnover = w.diff().abs().fillna(w.abs())
    paid = (
        pd.Series(0.0, index=gross.index)
        if execution_share == 0
        else execution_share * cost * (turnover + 2 * w.abs() / roll_days)
    )
    return (-w * gross - paid).rename("pnl")
