"""Pre-registered monthly ATM straddle driven by the surface forecast (plan of 2026-12-13).

Prints the verdict tables (H1, H2a-c with Holm, H3) on the confirmation window (SPX entries
2008-01 to 2020-12) and the descriptive tables (design window 2021-01 to 2026-08, replicas,
decomposition, hedge-cost sensitivity, agreement with the OVDV mark). Per-roll tables are written
to ``reports/monthly_straddle/``. Nothing dated on or after the hold-out start is read.

    uv run python scripts/monthly_straddle.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import straddle_monthly as sm
from volsurf.bbg_history import load_tables, option_frame
from volsurf.data import PROCESSED, load_surface, surface_file
from volsurf.io import load_run

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "monthly_straddle"

CONFIRMATION = ("2008-01", "2020-12")
DESIGN = ("2021-01", "2026-08")
REPLICAS = ["SX5E", "DAX", "NDX", "RUT"]
MARKETS = {
    "SPX": {
        "currency": "USD",
        "months": ("2008-01", "2026-08"),
        "runs": {
            "CL": "convlstm_long",
            "COMB": "comb_equal_long",
            "CNN": "cnn_conv_head_long",
            "AR1": "ar1_rolling252_huber_long",
        },
    },
    **{
        m: {
            "currency": "EUR" if m in ("SX5E", "DAX") else "USD",
            "months": DESIGN,
            "runs": {
                "CL": f"convlstm_{m.lower()}",
                "COMB": f"comb_equal_{m.lower()}",
                "CNN": f"cnn_conv_head_{m.lower()}",
                "AR1": f"ar1_rolling252_huber_{m.lower()}",
            },
        }
        for m in REPLICAS
    },
}
CONTROLS = ["SHORT", "MR", "REV"]
EXTRAS = ["LONG", "COMB", "CNN", "AR1"]


def surface_for(name: str) -> pd.DataFrame:
    """Actual surface of a run (primary file only); unknown ``<market>_v2`` names use the file pattern."""
    try:
        path = surface_file(name)
    except ValueError:
        market, version = name.rsplit("_", 1)
        path = PROCESSED / f"surface_{version}_{market}.pkl"
    return load_surface(path)


def strategy_positions(cfg: dict, actual: pd.DataFrame, node: tuple, dates: pd.DatetimeIndex) -> dict:
    out = {}
    for label, run in cfg["runs"].items():
        if (RUNS / run / "predictions.parquet").exists():
            preds, _ = load_run(RUNS / run)
            preds = preds[preds.index < sm.HOLDOUT_START]
            out[label] = sm.positions(sm.forecast_signal(preds, actual, node), dates)
    out["SHORT"] = pd.Series(-1.0, index=dates)
    out["LONG"] = pd.Series(1.0, index=dates)
    out["MR"] = sm.positions(sm.median_reversion_signal(actual, node), dates)
    out["REV"] = sm.positions(sm.reversal_signal(actual, node), dates)
    return out


def market_rolls(market: str, cfg: dict, tables: dict, es_half: pd.Series) -> dict[str, pd.DataFrame] | None:
    run_cl = RUNS / cfg["runs"]["CL"]
    if not (run_cl / "predictions.parquet").exists():
        return None
    _, meta = load_run(run_cl)
    actual = surface_for(meta["surface"])
    q = option_frame(tables["quotes"])
    chain = sm.valid_quotes(q[q["und"] == market])
    calendar = pd.DatetimeIndex(sorted(chain["date"].unique()))
    close = sm.load_close(market, tables["bands"])
    rate = sm.load_rate(cfg["currency"], tables["bands"], calendar)
    out = {}
    for tenor_name, tenor in sm.TENORS.items():
        rolls = sm.build_rolls(
            chain, close, rate, tenor, *cfg["months"], futures_half=es_half if market == "SPX" else None
        )
        pos = strategy_positions(cfg, actual, tenor.node, rolls.index)
        for label, s in pos.items():
            rolls[f"s_{label}"] = s
        z = actual[tenor.node]
        rolls["mark0"] = z.reindex(rolls.index).to_numpy()
        rolls["mark1"] = z.reindex(pd.DatetimeIndex(rolls["exit"])).to_numpy() if "exit" in rolls else np.nan
        rolls["market"], rolls["tenor"] = market, tenor_name
        out[tenor_name] = rolls
    return out


def window(rolls: pd.DataFrame, months: tuple[str, str]) -> pd.DataFrame:
    p = rolls.index.to_period("M")
    return rolls[(p >= pd.Period(months[0], "M")) & (p <= pd.Period(months[1], "M"))]


def strategies(rolls: pd.DataFrame) -> list[str]:
    order = ["CL", *CONTROLS, *EXTRAS]
    return [k for k in order if f"s_{k}" in rolls]


def describe(rolls: pd.DataFrame) -> pd.DataFrame:
    """Descriptive table per strategy (no verdicts)."""
    ok = rolls[rolls["status"] == "ok"]
    rows = {}
    for k in strategies(rolls):
        s = ok[f"s_{k}"]
        n = sm.net_pnl(ok, s).dropna()
        traded = s != 0
        test = sm.bootstrap_test(n)
        vega = s * ok["vega_part"]
        row = {
            "rolls": len(ok),
            "traded": int(traded.sum()),
            "long_share": float((s[traded] > 0).mean()) if traded.any() else np.nan,
            "mean_net": test["mean"],
            "lo": test["lo"],
            "hi": test["hi"],
            "p": test["p"],
            "median_net": float(n.median()),
            "hit": float((n[traded] > 0).mean()) if traded.any() else np.nan,
            "worst": float(n.min()),
            "mid": float((s * ok["g"]).mean()),
            "vega_part": float(vega.mean()),
            "remainder": float((s * ok["g"] - vega).mean()),
            "unhedged_net": float((s * ok["unhedged"] - s.abs() * ok["c"]).mean()),
        }
        if "hedge_cost" in ok:
            row["net_hedge_cost"] = float((n - s.abs() * ok["hedge_cost"]).mean())
        rows[k] = row
    return pd.DataFrame(rows).T


def status_counts(rolls: pd.DataFrame) -> dict:
    c = rolls["status"].value_counts().to_dict()
    ok = rolls[rolls["status"] == "ok"]
    c["exit_shift_1"] = int((ok["exit_shift"] == 1).sum())
    c["carried_days"] = int(ok["carried"].sum())
    return c


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(float_format=lambda v: f"{v:.3f}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    print(
        "duplicated valid (ticker, date) quotes with conflicting values:",
        sm.duplicate_conflicts(tables["quotes"]),
    )
    es_half = sm.front_future_half_spread(tables["bands"], "ES")
    data, pending = {}, []
    for market, cfg in MARKETS.items():
        r = market_rolls(market, cfg, tables, es_half)
        if r is None:
            pending.append(market)
        else:
            data[market] = r
            for tenor, rolls in r.items():
                rolls.to_csv(OUT / f"rolls_{market}_{tenor}.csv")
    print(f"markets run: {list(data)}; pending (no ConvLSTM run yet): {pending}")

    # ---------------- coverage
    print("\n== Coverage (roll statuses) ==")
    cov = {}
    for market, r in data.items():
        for tenor, rolls in r.items():
            wins = {"conf": CONFIRMATION, "design": DESIGN} if market == "SPX" else {"design": DESIGN}
            for wn, w in wins.items():
                cov[(market, tenor, wn)] = status_counts(window(rolls, w))
    print(fmt(pd.DataFrame(cov).T.fillna(0)))

    # ---------------- verdicts
    spx3 = window(data["SPX"]["3M"], CONFIRMATION)
    spx6 = window(data["SPX"]["6M"], CONFIRMATION)
    ok3 = spx3[spx3["status"] == "ok"]
    ok6 = spx6[spx6["status"] == "ok"]
    n3 = {k: sm.net_pnl(ok3, ok3[f"s_{k}"]) for k in ["CL", *CONTROLS]}
    tests = {"H1 (CL > 0)": sm.bootstrap_test(n3["CL"])}
    for label, x in zip(["H2a", "H2b", "H2c"], CONTROLS, strict=True):
        tests[f"{label} (CL - {x} > 0)"] = sm.bootstrap_test(n3["CL"] - n3[x])
    v = pd.DataFrame(tests).T
    v["p_holm"] = sm.holm(v["p"].astype(float))
    v["verdict"] = [sm.verdict(a, b, c) for a, b, c in zip(v["lo"], v["hi"], v["p_holm"], strict=True)]
    print("\n== Verdicts: SPX 3M, entries 2008-01 to 2020-12 (vol points per roll, net of crossing) ==")
    print(fmt(v))
    h3 = sm.bootstrap_test(sm.net_pnl(ok6, ok6["s_CL"]))
    h3["verdict"] = sm.verdict(h3["lo"], h3["hi"], h3["p"])
    print("\n== H3: SPX 6M, CL > 0, same window (alone) ==")
    print(fmt(pd.DataFrame({"H3 (CL 6M > 0)": h3}).T))
    no_trade = {k: int((ok3[f"s_{k}"] == 0).sum()) for k in strategies(ok3)}
    print(f"no-trade rolls (signal 0 or missing), SPX 3M confirmation: {no_trade}")

    # ---------------- descriptive
    for market, r in data.items():
        for tenor, rolls in r.items():
            wins = {"confirmation": CONFIRMATION, "design": DESIGN} if market == "SPX" else {"design": DESIGN}
            for wn, w in wins.items():
                print(f"\n== Descriptive: {market} {tenor}, {wn} window ==")
                print(fmt(describe(window(rolls, w))))

    print("\n== SPX 3M: mean net P&L by entry year ==")
    ok = data["SPX"]["3M"][data["SPX"]["3M"]["status"] == "ok"]
    by_year = pd.DataFrame({k: sm.net_pnl(ok, ok[f"s_{k}"]) for k in strategies(ok)})
    print(
        fmt(
            by_year.groupby(by_year.index.year)
            .mean()
            .assign(rolls=by_year.groupby(by_year.index.year).size())
        )
    )

    print("\n== Worst rolls, SPX 3M, CL ==")
    worst = sm.net_pnl(ok, ok["s_CL"]).nsmallest(5)
    print(fmt(ok.loc[worst.index, ["s_CL", "expiry", "strike", "iv0", "iv1", "g", "c"]].assign(net=worst)))

    # ---------------- pooled replicas
    reps = [m for m in REPLICAS if m in data]
    if reps:
        for tenor in sm.TENORS:
            per = {}
            for k in ["CL", *CONTROLS, "LONG"]:
                cols = []
                for m in reps:
                    rr = window(data[m][tenor], DESIGN)
                    rr = rr[rr["status"] == "ok"]
                    x = sm.net_pnl(rr, rr[f"s_{k}"])
                    x.index = x.index.to_period("M")
                    cols.append(x.rename(m))
                pooled = pd.concat(cols, axis=1).mean(axis=1)
                per[k] = {**sm.bootstrap_test(pooled), "markets": len(reps)}
            print(f"\n== Pooled replicas {reps}, {tenor}, mean across markets per roll month ==")
            print(fmt(pd.DataFrame(per).T))

    # ---------------- agreement contract IV vs OVDV mark
    print("\n== Agreement: contract IV change vs OVDV ATM mark change per roll (correlation) ==")
    agree = {}
    for market, r in data.items():
        for tenor, rolls in r.items():
            for wn, w in (
                {"conf": CONFIRMATION, "design": DESIGN} if market == "SPX" else {"design": DESIGN}
            ).items():
                x = window(rolls, w)
                x = x[x["status"] == "ok"]
                d_iv, d_mark = x["iv1"] - x["iv0"], x["mark1"] - x["mark0"]
                agree[(market, tenor, wn)] = {
                    "n": int((d_iv.notna() & d_mark.notna()).sum()),
                    "corr": d_iv.corr(d_mark),
                    "mean_iv_change": d_iv.mean(),
                    "mean_mark_change": d_mark.mean(),
                    "entry_gap_iv_minus_mark": (x["iv0"] - x["mark0"]).mean(),
                }
    print(fmt(pd.DataFrame(agree).T))


if __name__ == "__main__":
    main()
