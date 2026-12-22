"""Pre-registered monthly 95/105 strangle on 3-month SPX options (plan of 2026-12-21).

K1: ConvLSTM strangle net > 0. K2: strangle minus the ATM straddle of the same roll dates > 0. Holm
over both, blocks of 3 rolls. The window (2021-01 to 2026-08) was already used for the straddle, so a
positive result would not be a confirmation. Per-roll table in ``reports/monthly_strangle/``.

    uv run python scripts/monthly_strangle.py
"""

from pathlib import Path

import pandas as pd

from volsurf import straddle_monthly as sm
from volsurf import strangle as st
from volsurf.bbg_history import load_tables, option_frame
from volsurf.data import load_surface, surface_file
from volsurf.io import load_run

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "monthly_strangle"
WINDOW = ("2021-01", "2026-08")
WINGS = [("3MTH", 95.0), ("3MTH", 105.0)]
ATM = ("3MTH", 100.0)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    parsed = option_frame(tables["quotes"])
    parsed = parsed[parsed["und"] == "SPX"]
    chain = sm.valid_quotes(parsed)
    calendar = pd.DatetimeIndex(sorted(chain["date"].unique()))
    rate = sm.load_rate("USD", tables["bands"], calendar)
    rolls = sm.roll_dates(calendar, WINDOW[0], "2100-12")
    months = sm.roll_dates(calendar, *WINDOW)
    pairs = st.monthly_pairs(parsed[parsed["sheet"].str.startswith("14_SPX")], months)
    strangle = st.strangle_rolls(pairs, chain, calendar, rolls, rate)

    preds, _ = load_run(ROOT / "runs" / "convlstm_long")
    actual = load_surface(surface_file("spx_v2"))
    wing_signal = sum(sm.forecast_signal(preds, actual, node) for node in WINGS) / len(WINGS)
    strangle["s_CL"] = sm.positions(wing_signal, strangle.index)
    straddle = sm.build_rolls(chain, sm.load_close("SPX"), rate, sm.TENORS["3M"], *WINDOW)
    straddle["s_CL"] = sm.positions(sm.forecast_signal(preds, actual, ATM), straddle.index)
    strangle.to_csv(OUT / "rolls_SPX_3M.csv")
    print("strangle rolls:", strangle["status"].value_counts().to_dict())
    print("straddle rolls:", straddle["status"].value_counts().to_dict())
    print("dropped months:", [f"{t:%Y-%m} {s}" for t, s in strangle["status"].items() if s != "ok"])

    ok = strangle[strangle["status"] == "ok"]
    base = straddle[straddle["status"] == "ok"]
    exits = pd.DatetimeIndex(ok["exit"])
    wings = actual[WINGS].mean(axis=1)
    ceiling = (wings.reindex(exits).to_numpy() - wings.reindex(ok.index)).abs().mean()
    atm_move = actual[ATM].reindex(pd.DatetimeIndex(base["exit"])).to_numpy() - actual[ATM].reindex(
        base.index
    )
    gate = {
        "strangle": {"cost": ok["c"].mean(), "cost_median": ok["c"].median(), "ceiling": ceiling},
        "straddle": {
            "cost": base["c"].mean(),
            "cost_median": base["c"].median(),
            "ceiling": atm_move.abs().mean(),
        },
    }
    gate = pd.DataFrame(gate).T
    gate["ratio"] = gate["cost"] / gate["ceiling"]
    print("\n== Cost gate (vol points per unit of entry vega) ==\n", gate.round(3).to_string())

    net = sm.net_pnl(ok, ok["s_CL"])
    diff = (net - sm.net_pnl(base, base["s_CL"])).dropna()
    tests = pd.DataFrame(
        {"K1 strangle CL > 0": sm.bootstrap_test(net), "K2 strangle - straddle > 0": sm.bootstrap_test(diff)}
    ).T
    tests["p_holm"] = sm.holm(tests["p"])
    tests["verdict"] = [sm.verdict(*r) for r in tests[["lo", "hi", "p_holm"]].to_numpy()]
    print("\n== Verdicts (vol points per roll, net) ==\n", tests.round(3).to_string())

    rows = {}
    for name, frame in (("strangle", ok), ("straddle", base)):
        ones = pd.Series(1.0, index=frame.index)
        for label, s in (("CL", frame["s_CL"]), ("SHORT", -ones), ("LONG", ones)):
            n = sm.net_pnl(frame, s)
            t = sm.bootstrap_test(n)
            rows[(name, label)] = {
                "rolls": len(frame),
                "net": t["mean"],
                "lo": t["lo"],
                "hi": t["hi"],
                "mid": (s * frame["g"]).mean(),
                "vega_part": (s * frame["vega_part"]).mean(),
                "long_share": (s > 0).mean(),
                "worst": n.min(),
            }
    print("\n== Descriptive ==\n", pd.DataFrame(rows).T.round(3).to_string())
    joint = ok.join(base, rsuffix="_atm", how="inner")
    print(f"\nsame sign as the straddle signal: {(joint['s_CL'] == joint['s_CL_atm']).mean():.3f}")
    print(f"correlation of the long P&L at mid: {joint['g'].corr(joint['g_atm']):.3f}")


if __name__ == "__main__":
    main()
