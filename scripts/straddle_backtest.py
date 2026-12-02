"""One-day delta-hedged ATM straddle backtest on SPXW quotes at 17:00 ET (pre-registered, part C).

Signals: the forecast change of the 30-day ATM point (ConvLSTM primary; CNN, AR(1)), always long and
always short. Executions: mid, half (0.5 x the half-spread each way) and full crossing. Also the
vega-only P&L on the quotes' own implied vols. Writes to runs/_diagnostics_economics/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import newey_west_variance, state_instrument
from volsurf.economics import forecast_change, positions
from volsurf.io import load_run
from volsurf.straddles import EXECUTIONS, load_quotes, quote_implied_vols, straddle_pnl, straddle_trades

OUT = Path("runs/_diagnostics_economics")
ATM30 = ("30DAY", 100.0)
END = pd.Timestamp("2026-10-07")
MODELS = {"ConvLSTM": "convlstm_long", "CNN": "cnn_conv_head_long", "AR(1)": "ar1_rolling252_huber_long"}
QUANTILES = [0.0, 0.5, 0.8, 0.9]


def stats_row(pnl: pd.Series, position: pd.Series) -> dict:
    missing = int(pnl.isna().sum())
    pnl = pnl.dropna()
    if pnl.empty:
        return {
            "days": 0,
            "missing": missing,
            "trades": 0,
            "mean": float("nan"),
            "t_nw": float("nan"),
            "p_nw": float("nan"),
            "sharpe_ann": float("nan"),
        }
    var = newey_west_variance(pnl.to_numpy()) / len(pnl)
    t = float(pnl.mean() / np.sqrt(var)) if var > 0 else float("nan")
    return {
        "days": len(pnl),
        "missing": missing,
        "trades": int((position.reindex(pnl.index) != 0).sum()),
        "mean": float(pnl.mean()),
        "t_nw": t,
        "p_nw": float(2 * stats.norm.sf(abs(t))),
        "sharpe_ann": float(pnl.mean() / pnl.std() * np.sqrt(252)) if pnl.std() > 0 else float("nan"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    actual = load_surface(surface_file("spx_v2"))
    trades = straddle_trades(load_quotes(), calendar=actual.index)
    trades = trades[trades.index <= END]
    trades = trades.join(quote_implied_vols(trades))
    complete = ~trades["missing_exit"]
    missing_exits = int(trades["missing_exit"].sum())
    # the signal for the trade entered at the close of t is the forecast for t+1 made with data to t
    signals, missing_signals = {}, {}
    for label, run in MODELS.items():
        preds, _ = load_run(Path("runs") / run)
        f = forecast_change(preds, actual, ATM30)  # indexed by the forecast day t+1
        f = f.shift(-1)  # move it to the entry day t (the previous trading day)
        missing_signals[label] = int(f.reindex(trades.index[complete]).isna().sum())
        signals[label] = f.dropna()
    rows, iv_rows = [], []
    for label, f in signals.items():
        for q in QUANTILES:
            pos = positions(f, q).reindex(trades.index).fillna(0.0)
            for execution in EXECUTIONS:
                pnl = straddle_pnl(trades, pos, execution)
                rows.append({"signal": label, "quantile": q, "execution": execution, **stats_row(pnl, pos)})
            # Bloomberg's IVOL_MID is a pre-close snapshot like OVDV; the quote IVs are on the 17:00 clock
            for source, change in [
                ("IVOL_MID", trades["iv1"] - trades["iv0"]),
                ("17:00 mid", trades["qiv1"] - trades["qiv0"]),
            ]:
                iv_pnl = pos * change
                iv_rows.append({"signal": label, "quantile": q, "iv": source, **stats_row(iv_pnl, pos)})
    for label, sign in [("always long", 1.0), ("always short", -1.0)]:
        pos = pd.Series(sign, index=trades.index)
        for execution in EXECUTIONS:
            pnl = straddle_pnl(trades, pos, execution)
            rows.append({"signal": label, "quantile": 0.0, "execution": execution, **stats_row(pnl, pos)})
    table = pd.DataFrame(rows).set_index(["signal", "quantile", "execution"])
    iv_table = pd.DataFrame(iv_rows).set_index(["signal", "quantile", "iv"])

    # primary signal by year and by tercile of the ex-ante vol state, full crossing and mid
    pos = positions(signals["ConvLSTM"]).reindex(trades.index).fillna(0.0)
    state = state_instrument(actual).shift(-1).reindex(trades.index)  # known at the close of t
    split = []
    for execution in ("mid", "full"):
        pnl = straddle_pnl(trades, pos, execution)
        for year, part in pnl.groupby(pnl.index.year):
            split.append({"execution": execution, "group": str(year), **stats_row(part, pos)})
        for tercile, part in pnl.groupby(pd.qcut(state, 3, labels=["low", "mid", "high"]), observed=True):
            split.append({"execution": execution, "group": f"state {tercile}", **stats_row(part, pos)})
    split = pd.DataFrame(split).set_index(["execution", "group"])

    costs = (trades.loc[complete, "half0"] / trades.loc[complete, "vega0"]).describe()
    tenor = (
        (trades.loc[complete, "expiry"] - trades.index[complete])
        .dt.days.describe()[["min", "50%", "max"]]
        .to_dict()
    )
    text = (
        f"Trades: {len(trades)} entry days ({int(complete.sum())} complete, {missing_exits} missing exits), "
        f"{trades.index[0].date()} -> {trades.index[-1].date()}; "
        f"days to expiry (complete) {tenor}\n"
        f"Missing signals on complete days (flat): {missing_signals}\n"
        f"Entry half-spread of complete straddles in vol points: {costs.round(3).to_dict()}\n\n"
        "Straddle P&L per day, vol points per unit of entry vega\n"
        f"{table.round(4).to_string()}\n\n"
        "Vega-only P&L (sign x change of the straddle's IV, vol points): IVOL_MID or the 17:00 quote mids\n"
        f"{iv_table.round(4).to_string()}\n\n"
        "ConvLSTM, every day: by year and by ex-ante vol state\n"
        f"{split.round(4).to_string()}\n"
    )
    (OUT / "straddle_backtest.txt").write_text(text)
    table.to_csv(OUT / "straddle_backtest.csv")
    print(text)


if __name__ == "__main__":
    main()
