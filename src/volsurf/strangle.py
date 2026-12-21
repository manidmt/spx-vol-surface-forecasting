"""Monthly-held delta-hedged 95/105 strangle on listed SPX options (pre-registered 2026-12-21).

The pair of each month is the one requested ex ante in the data panel: the put and the call whose
request starts on the roll date. It is closed at the next roll date, or one session later, and is
dropped (never replaced) when a leg lacks a valid quote at entry or exit. The two strikes differ, so
put-call parity on the strangle itself gives no forward: the forward of each day comes from the
at-the-money pair of the same expiry. Valuation, hedge and P&L units follow
``volsurf.straddle_monthly``: vol points per unit of entry vega, the sum of the vegas of both legs.
"""

import numpy as np
import pandas as pd

from volsurf.straddle_monthly import (
    black76_delta,
    black76_iv,
    black76_vega,
    choose_exit,
    hedge_pnl,
    parity_forward,
)


def monthly_pairs(panel: pd.DataFrame, rolls: pd.DatetimeIndex) -> pd.DataFrame:
    """Expiry, put strike and call strike requested from each roll date (NaN when a leg is missing).

    ``panel``: parsed quotes of the strangle panel (``option_frame`` columns, ``req_from`` and
    ``req_to``). A request that also ends on the roll date is the last day of the previous pair.
    """
    start, end = (pd.to_datetime(panel[c].astype(str)) for c in ("req_from", "req_to"))
    rows = []
    for t in rolls:
        x = panel[(start == t) & (end > t)].drop_duplicates("ticker")
        puts, calls = x[x["cp"] == "P"], x[x["cp"] == "C"]
        row = {"entry": t, "expiry": pd.NaT, "put": np.nan, "call": np.nan}
        if len(puts) == 1 and len(calls) == 1 and puts["expiry"].iloc[0] == calls["expiry"].iloc[0]:
            row |= {"expiry": puts["expiry"].iloc[0], "put": puts["strike"].iloc[0]}
            row |= {"call": calls["strike"].iloc[0]}
        elif len(puts) > 1 or len(calls) > 1:
            raise ValueError(f"more than one pair requested on {t.date()}")
        rows.append(row)
    return pd.DataFrame(rows).set_index("entry")


def atm_forward(chain: pd.DataFrame, expiry: pd.Timestamp, rate: pd.Series) -> pd.Series:
    """Daily parity forward of ``expiry`` from the strike where call and put are closest in price."""
    x = chain[chain["expiry"] == expiry].pivot_table(index=["date", "strike"], columns="cp", values="mid")
    if not {"C", "P"} <= set(x.columns):
        return pd.Series(dtype=float)
    x = x.dropna(subset=["C", "P"]).reset_index()
    x["gap"] = (x["C"] - x["P"]).abs()
    best = x.sort_values(["date", "gap", "strike"]).groupby("date").first()
    tau = (expiry - best.index).days.to_numpy() / 365.0
    r = rate.reindex(best.index).to_numpy()
    return pd.Series(parity_forward(best["strike"], best["C"], best["P"], r, tau), index=best.index).dropna()


def strangle_path(
    legs: pd.DataFrame, forward: pd.Series, rate: pd.Series, expiry: pd.Timestamp, put: float, call: float
) -> pd.DataFrame:
    """Daily valuation on the days with both legs (``mid_C`` ... ``half_P``) and a forward."""
    p = legs.join(forward.rename("F"), how="inner")
    p["tau"] = (expiry - p.index).days.to_numpy() / 365.0
    p["r"] = rate.reindex(p.index).to_numpy()
    p["delta"], p["vega"], p["iv"] = 0.0, 0.0, 0.0
    for cp, strike in (("C", call), ("P", put)):
        vol = black76_iv(p[f"mid_{cp}"], p["F"], strike, p["tau"], p["r"], cp)
        vega = black76_vega(p["F"], strike, p["tau"], p["r"], vol)
        p[f"iv_{cp}"] = 100 * vol
        p["delta"] += black76_delta(p["F"], strike, p["tau"], vol, cp)
        p["vega"] += vega
        p["iv"] += 100 * vol * vega
    p["iv"] /= p["vega"]
    return p


def strangle_rolls(
    pairs: pd.DataFrame,
    chain: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    rolls: pd.DatetimeIndex,
    rate: pd.Series,
) -> pd.DataFrame:
    """One row per month: status, exit and, when ``ok``, ``g`` (mid P&L of a long strangle), ``c`` (cost)."""
    out = []
    for t, pair in pairs.iterrows():
        row = {"entry": t, **pair, "status": "no_pair"}
        later = rolls[rolls > t]
        if pd.isna(pair["expiry"]) or not len(later):
            out.append(row)
            continue
        after = calendar[calendar > later[0]]
        end = after[0] if len(after) else later[0]
        x = chain[(chain["expiry"] == pair["expiry"]) & chain["date"].between(t, end)]
        sides = []
        for cp, strike in (("C", pair["call"]), ("P", pair["put"])):
            leg = x[(x["cp"] == cp) & (x["strike"] == strike)].set_index("date")[["mid", "half"]]
            sides.append(leg.add_suffix(f"_{cp}"))
        legs = sides[0].join(sides[1], how="inner").sort_index()
        path = strangle_path(
            legs, atm_forward(x, pair["expiry"], rate), rate, pair["expiry"], pair["put"], pair["call"]
        )
        path = path[np.isfinite(path[["iv", "delta", "vega"]]).all(axis=1)]
        exit_, shift = choose_exit(path.index, calendar, later[0])
        if t not in path.index or exit_ is None:
            out.append({**row, "status": "no_entry" if t not in path.index else "no_exit"})
            continue
        path = path.loc[t:exit_]
        a, b, vega = path.iloc[0], path.iloc[-1], path["vega"].iloc[0]
        premium = (b["mid_C"] + b["mid_P"]) - (a["mid_C"] + a["mid_P"])
        half = a["half_C"] + a["half_P"] + b["half_C"] + b["half_P"]
        row |= {"status": "ok", "exit": exit_, "exit_shift": shift, "n_valid": len(path), "vega0": vega}
        row |= {"g": (premium + hedge_pnl(path)[0]) / vega, "c": half / vega}
        row |= {"iv0": a["iv"], "iv1": b["iv"], "vega_part": b["iv"] - a["iv"]}
        out.append(row)
    return pd.DataFrame(out).set_index("entry")
