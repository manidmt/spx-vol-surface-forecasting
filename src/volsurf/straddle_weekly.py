"""Weekly ~30D delta-hedged straddle on pre-selected contracts (pre-registered 2026-12-14).

Each week the visit-3 kit requested one (expiry, strike) pair per vehicle, chosen ex ante, from the
first close of the week to the first session of the next week. Construction:

1. Week = one (expiry, strike) pair of one sheet; its requested range runs from the earliest
   ``req_from`` to the latest ``req_to`` of that pair in the sheet (requests that returned a
   Bloomberg error count as planned weeks with no data).
2. Exit = the last session of the market calendar inside the requested range; the week is dropped
   when either leg lacks a valid quote there (never replaced by another contract). Entry = the first
   session in the range with both legs valid. Holding (calendar days) must be in [4, 10].
3. Valuation, hedge, P&L and cost as in ``volsurf.straddle_monthly`` (``value_path``,
   ``roll_result``): vol points per unit of entry vega, net of the half-spreads of both legs at
   entry and exit.
"""

import numpy as np
import pandas as pd

from volsurf import straddle_monthly as sm
from volsurf.bbg_history import option_frame

NODE = ("30DAY", 100.0)
HOLD_MIN, HOLD_MAX = 4, 10
BLOCK = 4
COMMISSION_USD = 0.65  # per contract and leg trade
LEG_TRADES = 4  # call and put, at entry and at exit
MULTIPLIER = 100


def _day(v) -> pd.Timestamp:
    return pd.to_datetime(str(int(v)), format="%Y%m%d")


def requested_weeks(quotes: pd.DataFrame, errors: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (sheet, expiry, strike): ``req_from`` (earliest), ``req_to`` (latest), ``requests``.

    ``quotes`` and ``errors`` are the raw rows of one vehicle's weekly sheets (``bbg_history``
    tables); option tickers are parsed here. ``error`` is True when every request of the pair
    returned a Bloomberg error instead of data.
    """
    parts = [option_frame(quotes).assign(error=False)]
    if errors is not None and len(errors):
        parts.append(option_frame(errors).assign(error=True))
    x = pd.concat(parts, ignore_index=True)
    x = x.drop_duplicates(["sheet", "expiry", "strike", "req_from", "req_to", "error"])
    x["req_from"] = x["req_from"].map(_day)
    x["req_to"] = x["req_to"].map(_day)
    keys = ["sheet", "expiry", "strike"]
    req = x.drop_duplicates([*keys, "req_from", "req_to"])
    out = x.groupby(keys).agg(req_from=("req_from", "min"), req_to=("req_to", "max"), error=("error", "all"))
    out["requests"] = req.groupby(keys).size()
    return out.reset_index().sort_values(["req_from", "sheet", "expiry", "strike"]).reset_index(drop=True)


def build_week(
    chain: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    rate: pd.Series,
    expiry: pd.Timestamp,
    strike: float,
    req_from: pd.Timestamp,
    req_to: pd.Timestamp,
) -> dict:
    """Status, dates and (when ``ok``) the ``roll_result`` fields of one requested week.

    Statuses, checked in this order: ``no_session`` (no calendar session in the range),
    ``no_exit`` (a leg is not valid on the last session), ``no_entry``, ``holding`` (holding
    outside [HOLD_MIN, HOLD_MAX] days), ``no_rate``, ``no_vega``, ``ok``.
    """
    sessions = calendar[(calendar >= req_from) & (calendar <= req_to)]
    if len(sessions) == 0:
        return {"status": "no_session"}
    exit_ = sessions[-1]
    legs = sm.legs_frame(chain, expiry, strike, req_from, exit_)
    row = {"exit": exit_}
    if exit_ not in legs.index:
        return {**row, "status": "no_exit"}
    entry = legs.index[0]
    days = (exit_ - entry).days
    row.update(entry=entry, days=days, dte=(expiry - entry).days)
    if days == 0:
        return {**row, "status": "no_entry"}
    if not HOLD_MIN <= days <= HOLD_MAX:
        return {**row, "status": "holding"}
    r = rate.reindex(legs.index)
    if r.isna().any():
        return {**row, "status": "no_rate"}
    path = sm.value_path(legs, r, expiry, strike)
    if not np.isfinite(path["vega"].iloc[0]) or path["vega"].iloc[0] <= 0:
        return {**row, "status": "no_vega"}
    return {**row, "status": "ok", **sm.roll_result(path)}


def build_weeks(
    weeks: pd.DataFrame, chain: pd.DataFrame, calendar: pd.DatetimeIndex, rate: pd.Series
) -> pd.DataFrame:
    """``requested_weeks`` rows with the ``build_week`` result; error requests get ``bbg_error``."""
    rows = []
    for w in weeks.itertuples(index=False):
        base = w._asdict()
        if w.error:
            rows.append({**base, "status": "bbg_error"})
            continue
        rows.append({**base, **build_week(chain, calendar, rate, w.expiry, w.strike, w.req_from, w.req_to)})
    return pd.DataFrame(rows)


def commission_vol(vega0, per_contract: float = COMMISSION_USD, trades: int = LEG_TRADES) -> np.ndarray:
    """Commission per week in vol points per unit of entry vega (``vega0`` per share, per vol point)."""
    return trades * per_contract / (MULTIPLIER * np.asarray(vega0, dtype=float))


def bootstrap_test(x, n_boot: int = 10_000, seed: int = 0) -> dict:
    """``straddle_monthly.bootstrap_test`` with blocks of ``BLOCK`` consecutive valid weeks."""
    return sm.bootstrap_test(x, block=BLOCK, n_boot=n_boot, seed=seed)
