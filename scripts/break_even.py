"""Break-even costs of the long-sample forecasts (pre-registered) and the bid-ask of SPXW options.

Part 1: for each model, grid point, window and ex-ante signal threshold, the stylised one-day vega
trade of ``volsurf.economics``. Part 2: the bid-ask of the SPXW options downloaded at 17:00 ET
(visit 2), in vol points (price spread / Black-Scholes vega at the mid implied volatility).
Writes tables to runs/_diagnostics_economics/.
"""

from pathlib import Path

import pandas as pd

from volsurf.data import load_surface, surface_file
from volsurf.dataset import VISIT2
from volsurf.economics import bs_vega, forecast_change, positions, realised_change, trade_summary
from volsurf.io import load_run

OUT = Path("runs/_diagnostics_economics")
MODELS = ["convlstm_long", "cnn_conv_head_long", "ar1_rolling252_huber_long"]
POINTS = [("30DAY", 100.0), ("60DAY", 100.0), ("3MTH", 100.0), ("30DAY", 90.0), ("30DAY", 110.0)]
WINDOWS = {"B 2008-2026": ("2008-01-02", "2026-10-07"), "A 2021-2026": ("2021-01-04", "2026-10-07")}
QUANTILES = [0.0, 0.5, 0.8, 0.9]


def break_even_table(actual: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        preds, _ = load_run(Path("runs") / model)
        for point in POINTS:
            f_all = forecast_change(preds, actual, point)
            r_all = realised_change(actual, point, preds.index)
            for window, (start, end) in WINDOWS.items():
                for q in QUANTILES:
                    rows.append(
                        {
                            "model": model,
                            "point": f"{point[0]} {point[1]:g}",
                            "window": window,
                            "quantile": q,
                            **_restrict(f_all, r_all, q, start, end),
                        }
                    )
    return pd.DataFrame(rows).set_index(["window", "point", "model", "quantile"]).sort_index()


def _restrict(f: pd.Series, r: pd.Series, q: float, start: str, end: str) -> dict:
    """Trade summary over [start, end]; the ex-ante thresholds also use the forecasts before ``start``."""
    position = positions(f.dropna(), q).reindex(f.index)
    # the positions are a signal whose sign reproduces them (0 = no trade); missing days stay NaN
    return trade_summary(position[start:end], r[start:end])


def option_spreads() -> pd.DataFrame:
    quotes = pd.read_csv(VISIT2 / "straddle_history.csv", parse_dates=["date"])
    quotes = quotes[quotes["PX_BID"].gt(0) & quotes["PX_ASK"].gt(quotes["PX_BID"]) & quotes["IVOL_MID"].gt(0)]
    parts = quotes["ticker"].str.extract(r"SPXW US (\d\d/\d\d/\d\d) ([CP])(\d+)")
    quotes = quotes.assign(
        expiry=pd.to_datetime(parts[0], format="%m/%d/%y"), kind=parts[1], strike=parts[2].astype(float)
    )
    spot = pd.read_csv(VISIT2 / "new_SPX_OHLCV.csv", parse_dates=["date"]).set_index("date")["PX_LAST"]
    quotes = quotes.assign(spot=quotes["date"].map(spot)).dropna(subset=["spot"])
    days = (quotes["expiry"] - quotes["date"]).dt.days
    quotes = quotes.assign(days=days, moneyness=100 * quotes["strike"] / quotes["spot"])
    vega = bs_vega(quotes["spot"], quotes["strike"], quotes["days"] / 365.0, quotes["IVOL_MID"] / 100.0)
    quotes = quotes.assign(spread_vol=(quotes["PX_ASK"] - quotes["PX_BID"]) / vega)
    buckets = quotes[quotes["days"].between(20, 45)]
    buckets = buckets.assign(
        strike_bucket=pd.cut(
            buckets["moneyness"],
            [0, 92.5, 97.5, 102.5, 107.5, 200],
            labels=["<92.5", "92.5-97.5", "97.5-102.5", "102.5-107.5", ">107.5"],
        ),
        year=buckets["date"].dt.year,
    )
    return buckets.groupby(["strike_bucket", "kind"], observed=True)["spread_vol"].describe(
        percentiles=[0.25, 0.5, 0.75]
    )[["count", "25%", "50%", "75%"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    actual = load_surface(surface_file("spx_v2"))
    table = break_even_table(actual)
    spreads = option_spreads()
    text = (
        "Stylised one-day vega trade (vol points; break_even per unit of vega traded)\n"
        f"{table.round(4).to_string()}\n\n"
        "Full bid-ask of SPXW options at 17:00 ET, 20-45 days, in vol points (2021-2026)\n"
        f"{spreads.round(3).to_string()}\n"
    )
    (OUT / "break_even.txt").write_text(text)
    table.to_csv(OUT / "break_even.csv")
    spreads.to_csv(OUT / "option_spreads.csv")
    print(text)


if __name__ == "__main__":
    main()
