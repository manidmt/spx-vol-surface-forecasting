"""European surfaces (SX5E, DAX): pre-registered analysis (2026-12-13).

Within each market, against persistence: AR(1), CNN, linear twin and ConvLSTM on window P
(2015-01-02 → 2026-10-07) and the equal-weight combination of the four on window C (from
2016-01-04); DM (absolute loss, Newey-West 5) Holm-adjusted over the five, Clark-West alongside.
Robustness: R1 window P from 2016, R2 without flat-extrapolated days, R3 without suspect days
(``volsurf.dataset.suspect_days`` at t-1 or t).

Cross-market (secondary), window X: dates from 2016-01-04 common to SPX, NDX, RUT, SX5E and DAX.
For the ConvLSTM and the three-member equal combination (ConvLSTM, CNN, AR(1)), skill = 1 -
MAE / MAE_persistence in each market; gap = skill of a European market minus the mean US skill,
with a moving-block bootstrap interval (21-day blocks, whole dates, 10,000 resamples) against
±0.3 %. Writes tables to runs/_diagnostics_euro/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from volsurf.data import flat_days, load_surface, surface_file
from volsurf.dataset import suspect_days
from volsurf.diagnostics import block_bootstrap_means, clark_west, dm_absolute, equivalence, relative_mae
from volsurf.io import load_run
from volsurf.metrics import errors, mae_by_tenor, select_days

OUT = Path("runs/_diagnostics_euro")
RUNS = Path("runs")
MARGIN = 0.003
END = pd.Timestamp("2026-10-07")
P_START, C_START = pd.Timestamp("2015-01-02"), pd.Timestamp("2016-01-04")
EU = ["sx5e", "dax"]
US = ["spx", "ndx", "rut"]
MODELS = ["ar1_rolling252_huber", "cnn_conv_head", "cnn_linear", "convlstm"]
# market -> (surface, run suffix, three-member equal combination run)
MARKETS = {
    "spx": ("spx_v2", "_long", "comb_equal3_long"),
    "ndx": ("ndx_v2", "_ndx", "comb_equal_ndx"),  # its members are ConvLSTM, CNN and AR(1)
    "rut": ("rut_v2", "_rut", "comb_equal_rut"),
    "sx5e": ("sx5e_v2", "_sx5e", "comb_equal3_sx5e"),
    "dax": ("dax_v2", "_dax", "comb_equal3_dax"),
}


def excluded(market: str, kind: str | None, index: pd.DatetimeIndex) -> pd.DatetimeIndex | None:
    """Days of ``index`` dropped by robustness check ``kind`` ("R2", "R3" or None)."""
    surface = MARKETS[market][0]
    if kind == "R2":
        return flat_days(surface, index)
    if kind == "R3":
        bad = suspect_days(load_surface(surface_file(surface)))
        touched = bad | bad.shift(1, fill_value=False)
        return index[index.isin(touched.index[touched.to_numpy()])]
    return None


def market_errors(market: str, names: list[str], start, robustness: str | None = None) -> dict:
    surface, _, _ = MARKETS[market]
    preds = {n: load_run(RUNS / n)[0] for n in names}
    first = next(iter(preds.values())).index
    preds = select_days(preds, start, END, excluded(market, robustness, first))
    return errors(load_surface(surface_file(surface)), preds)


def vs_persistence(errs: dict, reference: str) -> pd.DataFrame:
    e_ref, rows = errs[reference], {}
    for name, e in errs.items():
        if name == reference:
            continue
        dm_t, dm_p = dm_absolute(e_ref, e)
        rows[name] = {
            "n_days": len(e),
            "mae_ref": e_ref.abs().to_numpy().mean(),
            "vs_persistence": relative_mae(e_ref, e),
            "dm_t": dm_t,
            "dm_p": dm_p,
            "cw_p": clark_west(e_ref, e)[1],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def primary(market: str, robustness: str | None = None, p_start=P_START) -> pd.DataFrame:
    s = MARKETS[market][1]
    pers, models, comb = f"persistence{s}", [m + s for m in MODELS], f"comb_equal{s}"
    table_p = vs_persistence(market_errors(market, [pers, *models], p_start, robustness), pers)
    table_c = vs_persistence(market_errors(market, [pers, comb], C_START, robustness), pers)
    table = pd.concat([table_p, table_c])
    table["window"] = [f"P from {p_start.date()}"] * len(table_p) + [f"C from {C_START.date()}"]
    table["dm_holm"] = multipletests(table["dm_p"], method="holm")[1]
    table["more_accurate"] = (table["vs_persistence"] < 0) & (table["dm_holm"] < 0.05)
    return table


def descriptive(market: str) -> dict[str, pd.DataFrame]:
    s = MARKETS[market][1]
    pers, comb = f"persistence{s}", f"comb_equal{s}"
    names = [pers, *(m + s for m in MODELS)]
    errs = market_errors(market, names, P_START)
    mae = mae_by_tenor(errs)
    pairs = {
        "cnn vs convlstm": ("cnn_conv_head", "convlstm"),
        "ar1 vs cnn": ("ar1_rolling252_huber", "cnn_conv_head"),
        "ar1 vs convlstm": ("ar1_rolling252_huber", "convlstm"),
        "cnn vs linear twin": ("cnn_conv_head", "cnn_linear"),
    }
    rows = {}
    for label, (base, other) in pairs.items():
        dm_t, dm_p = dm_absolute(errs[base + s], errs[other + s])
        rows[label] = {"vs_base": relative_mae(errs[base + s], errs[other + s]), "dm_t": dm_t, "dm_p": dm_p}
    c_errs = market_errors(market, [pers, f"convlstm{s}", comb], C_START)
    test = equivalence(c_errs[pers], c_errs[f"convlstm{s}"], c_errs[comb], margin=MARGIN)
    dm_t, dm_p = dm_absolute(c_errs[f"convlstm{s}"], c_errs[comb])
    years = {}
    for name in [f"convlstm{s}", comb]:
        e, e_ref = c_errs[name], c_errs[pers]
        years[name] = (
            e.abs().mean(axis=1).groupby(e.index.year).mean()
            / e_ref.abs().mean(axis=1).groupby(e.index.year).mean()
            - 1
        )
    return {
        "by_tenor": mae.drop(index=pers) / mae.loc[pers] - 1,
        "pairs": pd.DataFrame.from_dict(rows, orient="index"),
        "comb_vs_convlstm": pd.DataFrame(
            [{**test, "dm_t": dm_t, "dm_p": dm_p}], index=["comb_equal vs ConvLSTM"]
        ),
        "by_year": pd.DataFrame(years),
    }


def daily_mae(market: str, model: str, robustness: str | None) -> pd.DataFrame:
    """Daily surface MAE of persistence and ``model`` ("convlstm" or "comb3") on the market's mask."""
    _, s, comb3 = MARKETS[market]
    name = f"convlstm{s}" if model == "convlstm" else comb3
    errs = market_errors(market, [f"persistence{s}", name], C_START, robustness)
    return pd.DataFrame(
        {"pers": errs[f"persistence{s}"].abs().mean(axis=1), "model": errs[name].abs().mean(axis=1)}
    )


def gap_verdict(lower: float, upper: float) -> str:
    if -MARGIN <= lower and upper <= MARGIN:
        return "equivalent"
    if lower > MARGIN:
        return "wider in Europe"
    if upper < -MARGIN:
        return "narrower in Europe"
    return "indeterminate"


def cross_market(robustness: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Skills on the common dates and the pre-registered gaps (primary: EU vs mean US)."""
    markets = US + EU
    skills, gaps = {}, {}
    for model in ["convlstm", "comb3"]:
        daily = {m: daily_mae(m, model, robustness) for m in markets}
        dates = sorted(set.intersection(*(set(d.index) for d in daily.values())))
        x = np.column_stack(
            [daily[m].loc[dates, col].to_numpy() for m in markets for col in ("model", "pers")]
        )

        def skill(means, k):
            return 1 - means[2 * k] / means[2 * k + 1]

        for k, m in enumerate(markets):
            skills[(model, m)] = {"n_days": len(dates), "skill": skill(x.mean(axis=0), k)}
        us_idx = [markets.index(m) for m in US]
        for eu in EU:
            k = markets.index(eu)
            targets = {
                f"{eu} - mean US": lambda means, k=k, us_idx=us_idx: (
                    skill(means, k) - np.mean([skill(means, j) for j in us_idx])
                )
            }
            for us in US:
                j = markets.index(us)
                targets[f"{eu} - {us}"] = lambda means, k=k, j=j: skill(means, k) - skill(means, j)
            for label, fn in targets.items():
                point, lo, hi = block_bootstrap_means(x, fn)
                gaps[(model, label)] = {
                    "n_days": len(dates),
                    "gap": point,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "verdict": gap_verdict(lo, hi) if "mean US" in label else "descriptive",
                }
    return (
        pd.DataFrame.from_dict(skills, orient="index").rename_axis(["model", "market"]),
        pd.DataFrame.from_dict(gaps, orient="index").rename_axis(["model", "gap"]),
    )


def show(name: str, table: pd.DataFrame) -> None:
    table.to_csv(OUT / f"{name}.csv")
    print(f"{name}:\n{table.round(4)}\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        for market in EU:
            show(f"{market}_primary", primary(market))
            show(f"{market}_R1_2016", primary(market, p_start=C_START))
            show(f"{market}_R2_noflat", primary(market, "R2"))
            show(f"{market}_R3_nosuspect", primary(market, "R3"))
            for name, table in descriptive(market).items():
                show(f"{market}_{name}", table)
        for robustness in [None, "R3"]:
            skills, gaps = cross_market(robustness)
            tag = "" if robustness is None else f"_{robustness}"
            show(f"cross_skills{tag}", skills)
            show(f"cross_gaps{tag}", gaps)


if __name__ == "__main__":
    main()
