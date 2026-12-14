"""Pre-registered weekly ~30D straddle on the cheapest vehicles (plan of 2026-12-14).

Prints the verdicts (H1 SPY net > 0 and H2 SPY minus SHORT, Holm; H3 QQQ alone), the planned,
valid and dropped weeks, and the descriptive tables of the seven vehicles (net, mid, vega part,
hit rate, residual, spread terciles, cross-market Spearman, by year, sensitivities). Per-week
tables go to ``reports/weekly_straddle/``. Nothing dated on or after the hold-out start is read.

    uv run python scripts/weekly_straddle.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from volsurf import straddle_monthly as sm
from volsurf import straddle_weekly as sw
from volsurf.bbg_history import load_tables, option_frame
from volsurf.data import PROCESSED, load_surface, surface_file
from volsurf.io import load_run

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "weekly_straddle"

WINDOW = ("2021-01", "2026-09")
VEHICLES = {
    "SPY": ("19_SPY", "SPY", "USD", "long"),
    "QQQ": ("20_QQQ", "QQQ", "USD", "ndx"),
    "SPX": ("12_SPX", "SPX", "USD", "long"),
    "NDX": ("10_NDX", "NDX", "USD", "ndx"),
    "RUT": ("11_RUT", "RUT", "USD", "rut"),
    "SX5E": ("08_SX5E", "SX5E", "EUR", "sx5e"),
    "DAX": ("R2_DAX", "DAX", "EUR", "dax"),
}
COMMISSION = ("SPY", "QQQ")
ORDER = ["CL", "SHORT", "MR", "REV", "LONG", "COMB"]


def surface_for(name: str) -> pd.DataFrame:
    """Actual surface of a run (primary file only); unknown ``<market>_v2`` names use the file pattern."""
    try:
        path = surface_file(name)
    except ValueError:
        market, version = name.rsplit("_", 1)
        path = PROCESSED / f"surface_{version}_{market}.pkl"
    return load_surface(path)


def vehicle_weeks(name: str, tables: dict) -> pd.DataFrame:
    prefix, und, currency, suffix = VEHICLES[name]
    q, e = tables["quotes"], tables["quote_errors"]
    weeks = sw.requested_weeks(q[q["sheet"].str.startswith(prefix)], e[e["sheet"].str.startswith(prefix)])
    p = weeks["req_from"].dt.to_period("M")
    weeks = weeks[(p >= pd.Period(WINDOW[0], "M")) & (p <= pd.Period(WINDOW[1], "M"))]
    allq = option_frame(q)
    chain = sm.valid_quotes(allq[allq["und"] == und])
    calendar = pd.DatetimeIndex(sorted(chain["date"].unique()))
    rate = sm.load_rate(currency, tables["bands"], calendar)
    out = sw.build_weeks(weeks.reset_index(drop=True), chain, calendar, rate)

    _, meta = load_run(RUNS / f"convlstm_{suffix}")
    actual = surface_for(meta["surface"])
    mark = actual[sw.NODE]
    entry = pd.DatetimeIndex(out["entry"]) if "entry" in out else pd.DatetimeIndex([pd.NaT] * len(out))
    exit_ = pd.DatetimeIndex(out["exit"]) if "exit" in out else pd.DatetimeIndex([pd.NaT] * len(out))
    signals = {}
    for label, run in (("CL", f"convlstm_{suffix}"), ("COMB", f"comb_equal_{suffix}")):
        if (RUNS / run / "predictions.parquet").exists():
            preds, _ = load_run(RUNS / run)
            preds = preds[preds.index < sm.HOLDOUT_START]
            signals[label] = sm.forecast_signal(preds, actual, sw.NODE)
    signals["MR"] = sm.median_reversion_signal(actual, sw.NODE)
    signals["REV"] = sm.reversal_signal(actual, sw.NODE)
    for label, sig in signals.items():
        out[f"s_{label}"] = sm.positions(sig, entry).to_numpy()
    out["s_SHORT"] = -1.0
    out["s_LONG"] = 1.0
    out["mark0"] = mark.reindex(entry).to_numpy()
    out["mark1"] = mark.reindex(exit_).to_numpy()
    out["vehicle"] = name
    return out


def ok_sorted(weeks: pd.DataFrame) -> pd.DataFrame:
    ok = weeks[weeks["status"] == "ok"].copy()
    for col in ("entry", "exit", "expiry"):
        ok[col] = pd.to_datetime(ok[col])
    ok = ok.sort_values(["entry", "sheet"]).reset_index(drop=True)
    ok["d_iv"] = ok["iv1"] - ok["iv0"]
    ok["d_mark"] = ok["mark1"] - ok["mark0"]
    ok["comm"] = sw.commission_vol(ok["vega0"])
    return ok


def strategies(ok: pd.DataFrame) -> list[str]:
    return [k for k in ORDER if f"s_{k}" in ok]


def net(ok: pd.DataFrame, k: str) -> pd.Series:
    return sm.net_pnl(ok, ok[f"s_{k}"])


def describe(ok: pd.DataFrame, commission: bool) -> pd.DataFrame:
    rows = {}
    for k in strategies(ok):
        s = ok[f"s_{k}"]
        n = net(ok, k)
        traded = s != 0
        t = sw.bootstrap_test(n)
        sdiv = s * ok["d_iv"]
        ts = sw.bootstrap_test(sdiv)
        hit = (sdiv[traded] > 0).astype(float)
        th = sw.bootstrap_test(hit) if traded.any() else {"mean": np.nan, "lo": np.nan, "hi": np.nan}
        row = {
            "weeks": len(ok),
            "traded": int(traded.sum()),
            "long_share": float((s[traded] > 0).mean()) if traded.any() else np.nan,
            "net": t["mean"],
            "net_lo": t["lo"],
            "net_hi": t["hi"],
            "p": t["p"],
            "net_median": float(n.median()),
            "net_pos_share": float((n[traded] > 0).mean()) if traded.any() else np.nan,
            "worst": float(n.min()),
            "mid": float((s * ok["g"]).mean()),
            "s_dIV": ts["mean"],
            "s_dIV_lo": ts["lo"],
            "s_dIV_hi": ts["hi"],
            "hit": th["mean"],
            "hit_lo": th["lo"],
            "hit_hi": th["hi"],
            "hits": int(hit.sum()),
            "residual": float((s * ok["g"] - sdiv).mean()),
            "unhedged_net": float((s * ok["unhedged"] - s.abs() * ok["c"]).mean()),
        }
        if commission:
            row["net_with_comm"] = float((n - s.abs() * ok["comm"]).mean())
        rows[k] = row
    return pd.DataFrame(rows).T


def fmt(df: pd.DataFrame) -> str:
    return df.to_string(float_format=lambda v: f"{v:.3f}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    print(
        "duplicated valid (ticker, date) quotes with conflicting values:",
        sm.duplicate_conflicts(tables["quotes"]),
    )
    weeks = {}
    for name in VEHICLES:
        w = vehicle_weeks(name, tables)
        assert w["req_to"].max() < sm.HOLDOUT_START
        w.to_csv(OUT / f"weeks_{name}.csv", index=False)
        weeks[name] = w
    ok = {name: ok_sorted(w) for name, w in weeks.items()}

    # ---------------- planned, valid and dropped weeks
    print(f"\n== Weeks per vehicle (requested pairs with req_from in {WINDOW[0]}..{WINDOW[1]}) ==")
    cov = {}
    for name, w in weeks.items():
        c = w["status"].value_counts().to_dict()
        o = ok[name]
        cov[name] = {
            "planned": len(w),
            "valid": c.get("ok", 0),
            "dropped": len(w) - c.get("ok", 0),
            **{f"drop_{k}": v for k, v in c.items() if k != "ok"},
            "multi_request_pairs": int((w["requests"] > 1).sum()),
            "days_median": float(o["days"].median()),
            "dte_median": float(o["dte"].median()),
            "dup_entry_dates": int(o["entry"].duplicated().sum()),
            "carried_days": int(o["carried"].sum()),
            "no_trade_CL": int((o["s_CL"] == 0).sum()),
            "first_entry": o["entry"].min().date(),
            "last_exit": o["exit"].max().date(),
        }
    print(pd.DataFrame(cov).T.fillna(0).to_string())

    # ---------------- verdicts
    spy = ok["SPY"]
    cl, short = net(spy, "CL"), net(spy, "SHORT")
    v = pd.DataFrame(
        {"H1 SPY CL net > 0": sw.bootstrap_test(cl), "H2 SPY CL - SHORT > 0": sw.bootstrap_test(cl - short)}
    ).T
    v["p_holm"] = sm.holm(v["p"].astype(float))
    v["verdict"] = [sm.verdict(a, b, c) for a, b, c in zip(v["lo"], v["hi"], v["p_holm"], strict=True)]
    print(f"\n== Verdicts: SPY weekly, {WINDOW[0]}..{WINDOW[1]} (vol points per week, net of crossing) ==")
    print(fmt(v))
    qqq = ok["QQQ"]
    h3 = sw.bootstrap_test(net(qqq, "CL"))
    h3["verdict"] = sm.verdict(h3["lo"], h3["hi"], h3["p"])
    print("\n== H3: QQQ CL net > 0 (replica, alone) ==")
    print(fmt(pd.DataFrame({"H3 QQQ CL net > 0": h3}).T))

    # ---------------- descriptive per vehicle
    for name, o in ok.items():
        print(f"\n== Descriptive: {name} (s_dIV = mean of sign x contract IV change = signed vega part) ==")
        print(fmt(describe(o, name in COMMISSION)))

    print("\n== Cost, ceilings and agreement with the 30D ATM mark (all valid weeks) ==")
    agree = {}
    for name, o in ok.items():
        traded = o["s_CL"] != 0
        agree[name] = {
            "weeks": len(o),
            "cost_mean": o["c"].mean(),
            "cost_median": o["c"].median(),
            "ceiling_contract_E|dIV|": o["d_iv"].abs().mean(),
            "ceiling_mark_E|dmark|": o["d_mark"].abs().mean(),
            "corr_dIV_dmark": o["d_iv"].corr(o["d_mark"]),
            "mean_dIV": o["d_iv"].mean(),
            "mean_dmark": o["d_mark"].mean(),
            "CL_hit_vs_mark": float((o.loc[traded, "s_CL"] * o.loc[traded, "d_mark"] > 0).mean()),
            "CL_s_dmark": float((o["s_CL"] * o["d_mark"]).mean()),
            "comm_mean": o["comm"].mean() if name in COMMISSION else np.nan,
        }
    print(fmt(pd.DataFrame(agree).T))

    # ---------------- cost vs capture
    print("\n== Spread terciles within each vehicle (CL; capture = mean s_dIV / mean |dIV|) ==")
    terc = []
    for name, o in ok.items():
        b = pd.qcut(o["c"], 3, labels=["low", "mid", "high"])
        for lab, g in o.groupby(b, observed=True):
            terc.append(
                {
                    "vehicle": name,
                    "tercile": lab,
                    "weeks": len(g),
                    "cost": g["c"].mean(),
                    "E|dIV|": g["d_iv"].abs().mean(),
                    "CL_s_dIV": (g["s_CL"] * g["d_iv"]).mean(),
                    "capture": (g["s_CL"] * g["d_iv"]).mean() / g["d_iv"].abs().mean(),
                    "CL_mid": (g["s_CL"] * g["g"]).mean(),
                    "CL_net": net(g, "CL").mean(),
                    "SHORT_net": net(g, "SHORT").mean(),
                }
            )
    print(fmt(pd.DataFrame(terc).set_index(["vehicle", "tercile"])))

    cross = pd.DataFrame(
        {
            name: {
                "cost": o["c"].mean(),
                "CL_s_dIV": (o["s_CL"] * o["d_iv"]).mean(),
                "capture": (o["s_CL"] * o["d_iv"]).mean() / o["d_iv"].abs().mean(),
                "CL_net": net(o, "CL").mean(),
            }
            for name, o in ok.items()
        }
    ).T
    print("\n== Across vehicles: Spearman between mean cost per entry vega and CL capture (n = 7) ==")
    print(fmt(cross))
    for col in ("capture", "CL_s_dIV", "CL_net"):
        rho, p = stats.spearmanr(cross["cost"], cross[col])
        print(f"spearman(cost, {col}) = {rho:+.3f} (two-sided p {p:.3f})")

    # ---------------- by year
    for name, o in ok.items():
        by = pd.DataFrame({k: net(o, k) for k in strategies(o)})
        year = o["entry"].dt.year
        print(f"\n== {name}: mean net per week by entry year ==")
        print(fmt(by.groupby(year).mean().assign(weeks=by.groupby(year).size())))

    # ---------------- sensitivities (descriptive, block bootstrap as in the verdicts)
    print("\n== Sensitivities (descriptive): CL net and CL - SHORT under each cost/hedge variant ==")
    sens = {}
    for name in ("SPY", "QQQ"):
        o = ok[name]
        s_cl, s_sh = o["s_CL"], o["s_SHORT"]
        variants = {
            "base": (net(o, "CL"), net(o, "SHORT")),
            "unhedged": (
                s_cl * o["unhedged"] - s_cl.abs() * o["c"],
                s_sh * o["unhedged"] - s_sh.abs() * o["c"],
            ),
            "commission": (
                net(o, "CL") - s_cl.abs() * o["comm"],
                net(o, "SHORT") - s_sh.abs() * o["comm"],
            ),
        }
        for vn, (a, b) in variants.items():
            for lab, x in (("CL", a), ("CL-SHORT", a - b)):
                t = sw.bootstrap_test(x)
                sens[(name, vn, lab)] = {k: t[k] for k in ("n", "mean", "lo", "hi", "p")}
    print(fmt(pd.DataFrame(sens).T))

    print("\n== Worst SPY weeks, CL ==")
    worst = net(spy, "CL").nsmallest(5)
    print(
        fmt(
            spy.loc[
                worst.index, ["entry", "exit", "expiry", "strike", "s_CL", "iv0", "iv1", "g", "c"]
            ].assign(net=worst)
        )
    )


if __name__ == "__main__":
    main()
