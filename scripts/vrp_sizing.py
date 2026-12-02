"""Signal-sized short-volatility book on SPXW 30-day ATM straddles (pre-registered, part D).

A book short ``w_t`` units of vega of the delta-hedged ATM straddle of part C harvests the variance
risk premium every day. The constant book holds ``w = 1``; the sized books set ``w`` from the
ex-ante z-score of the forecast change of the 30-day ATM point. Costs: the half-spread on the change
in size and a round trip of the whole position every ``R`` days (rolling). The test is the daily
difference between the sized and the constant book, net of costs. Writes to
runs/_diagnostics_economics/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import newey_west_variance, state_instrument
from volsurf.economics import book_pnl, forecast_change, sizing_score
from volsurf.io import load_run
from volsurf.straddles import EXECUTIONS, load_quotes, quote_implied_vols, straddle_pnl, straddle_trades

OUT = Path("runs/_diagnostics_economics")
ATM30 = ("30DAY", 100.0)
END = pd.Timestamp("2026-10-07")
MODELS = {"ConvLSTM": "convlstm_long", "CNN": "cnn_conv_head_long", "AR(1)": "ar1_rolling252_huber_long"}
ROLLS = [21, 5, 1]
RULES = {
    "clip(1-z)": lambda z: (1 - z).clip(0, 2),
    "clip(1-z/2)": lambda z: (1 - 0.5 * z).clip(0, 2),
    "gate z>1": lambda z: pd.Series(np.where(z > 1, 0.0, 1.0), index=z.index),
}


def summary(pnl: pd.Series) -> dict:
    missing = int(pnl.isna().sum())
    pnl = pnl.dropna()
    if pnl.empty:
        return {
            "days": 0,
            "missing": missing,
            "mean": float("nan"),
            "t_nw": float("nan"),
            "p_nw": float("nan"),
            "sharpe_ann": float("nan"),
            "max_dd": float("nan"),
            "worst": float("nan"),
            "skew": float("nan"),
        }
    var = newey_west_variance(pnl.to_numpy()) / len(pnl)
    t = float(pnl.mean() / np.sqrt(var)) if var > 0 else float("nan")
    wealth = pnl.cumsum()
    return {
        "days": int(len(pnl)),
        "missing": missing,
        "mean": float(pnl.mean()),
        "t_nw": t,
        "p_nw": float(2 * stats.norm.sf(abs(t))),
        "sharpe_ann": float(pnl.mean() / pnl.std() * np.sqrt(252)) if pnl.std() > 0 else float("nan"),
        "max_dd": float((wealth.cummax() - wealth).max()),
        "worst": float(pnl.min()),
        "skew": float(stats.skew(pnl)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    actual = load_surface(surface_file("spx_v2"))
    trades = straddle_trades(load_quotes(), calendar=actual.index)
    trades = trades[trades.index <= END]
    trades = trades.join(quote_implied_vols(trades))
    complete = ~trades["missing_exit"]
    missing_exits = int(trades["missing_exit"].sum())
    long_one = pd.Series(1.0, index=trades.index)
    gross = {
        "straddle": straddle_pnl(trades, long_one, "mid"),  # delta-hedged mid P&L per unit of entry vega
        "vega-only": trades["qiv1"] - trades["qiv0"],  # IV change of the 17:00 mids, no gamma or theta
    }
    cost = trades["half0"] / trades["vega0"]

    scores = {}
    for label, run in MODELS.items():
        preds, _ = load_run(Path("runs") / run)
        f = forecast_change(preds, actual, ATM30).shift(-1).dropna()  # on the entry day t
        scores[label] = sizing_score(f).reindex(trades.index)
    missing = {label: int(z[complete].isna().sum()) for label, z in scores.items()}

    rows, book_rows = [], []
    for pnl_kind, g in gross.items():
        for execution, share in EXECUTIONS.items():
            for roll in ROLLS:
                constant = book_pnl(g, long_one, cost, share, roll)
                ok_c = constant.notna()
                book_rows.append(
                    {
                        "pnl": pnl_kind,
                        "execution": execution,
                        "roll": roll,
                        "book": "constant",
                        "signal": "-",
                        "mean_w": float(long_one[ok_c].mean()),
                        "turnover": float(long_one.diff().abs()[ok_c].mean()),
                        **summary(constant),
                    }
                )
                for label, z in scores.items():
                    for rule, size in RULES.items():
                        w = size(z).fillna(1.0)
                        sized = book_pnl(g, w, cost, share, roll)
                        ok = sized.notna() & constant.notna()
                        dw = w.diff().abs()
                        common = {
                            "pnl": pnl_kind,
                            "execution": execution,
                            "roll": roll,
                            "signal": label,
                            "book": rule,
                            "mean_w": float(w[ok].mean()),
                            "turnover": float(dw[ok].mean()),
                        }
                        book_rows.append({**common, **summary(sized)})
                        rows.append({**common, **summary(sized - constant)})
    keys = ["pnl", "execution", "roll", "signal", "book"]
    diff = pd.DataFrame(rows).set_index(keys)
    books = pd.DataFrame(book_rows).set_index(keys)

    # primary signal and rule by year and by tercile of the ex-ante vol state
    w = RULES["clip(1-z)"](scores["ConvLSTM"]).fillna(1.0)
    state = state_instrument(actual).shift(-1).reindex(trades.index)  # known at the close of t
    split = []
    for execution in ("mid", "full"):
        share = EXECUTIONS[execution]
        d = book_pnl(gross["straddle"], w, cost, share, 21) - book_pnl(
            gross["straddle"], long_one, cost, share, 21
        )
        for year, part in d.groupby(d.index.year):
            split.append({"execution": execution, "group": str(year), **summary(part)})
        for tercile, part in d.groupby(pd.qcut(state, 3, labels=["low", "mid", "high"]), observed=True):
            split.append({"execution": execution, "group": f"state {tercile}", **summary(part)})
    split = pd.DataFrame(split).set_index(["execution", "group"])

    primary = diff.loc[("straddle", "full", 21, "ConvLSTM", "clip(1-z)")]
    pd.set_option("display.width", 200)
    text = (
        f"Days: {len(trades)} entry days ({int(complete.sum())} complete, {missing_exits} missing exits) "
        f"({trades.index[0].date()} -> {trades.index[-1].date()}); "
        f"z missing on complete days (set to w = 1): {missing}\n"
        f"Entry half-spread (complete), vol points: median {cost[complete].median():.3f}, "
        f"mean {cost[complete].mean():.3f}\n\n"
        "PRIMARY: ConvLSTM, w = clip(1 - z, 0, 2), full execution, monthly roll; sized minus constant\n"
        f"{primary.round(4).to_string()}\n\n"
        "Sized minus constant book, daily, vol points per unit of vega\n"
        f"{diff.round(4).to_string()}\n\n"
        "Books\n"
        f"{books.round(4).to_string()}\n\n"
        "Primary difference by year and by ex-ante vol state (monthly roll)\n"
        f"{split.round(4).to_string()}\n"
    )
    (OUT / "vrp_sizing.txt").write_text(text)
    books.to_csv(OUT / "vrp_sizing_books.csv")
    diff.to_csv(OUT / "vrp_sizing_diff.csv")
    print(text)


if __name__ == "__main__":
    main()
