"""Forecast combination on the long sample (pre-registered, 2026-12-10).

Members (SPX): ConvLSTM, CNN, linear twin and AR(1); reference: persistence. Schemes (see
``volsurf.combine``): equal weights, skill-proportional, winner-takes-all and skill per cell, with
monthly weights from the last 252 valid days before each refit.

Primary tests, SPX 2009-01-02 → 2026-10-07: H1 equal-weight combination vs ConvLSTM; H2a-c the
three causal schemes vs equal weights. Measure ``(MAE_challenger - MAE_base) / MAE_persistence``
with a 95 % moving-block bootstrap interval (21-day blocks, whole dates) against ±0.3 %, plus DM
(absolute loss) Holm-adjusted over the four tests. 2009-2020, NDX and RUT are descriptive.
Writes tables to runs/_diagnostics_combine/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from volsurf.combine import combination_weights
from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import clark_west, dm_absolute, equivalence, relative_mae
from volsurf.ensemble import load_members
from volsurf.io import load_run
from volsurf.metrics import errors, mae_by_tenor, select_days

OUT = Path("runs/_diagnostics_combine")
RUNS = Path("runs")
MARGIN = 0.003
SCHEMES = ["equal", "skill", "winner", "skill_cell"]
PRIMARY = "SPX 2009-2026"
WINDOWS = {
    PRIMARY: ("spx_v2", "_long", "2009-01-02", "2026-10-07"),
    "SPX 2009-2020": ("spx_v2", "_long", "2009-01-02", "2020-12-31"),
    "NDX": ("ndx_v2", "_ndx", "2014-08-01", "2026-10-07"),
    "RUT": ("rut_v2", "_rut", "2014-08-01", "2026-10-07"),
}


def member_names(suffix: str) -> list[str]:
    if suffix == "_long":
        return ["convlstm_long", "cnn_conv_head_long", "cnn_linear_long", "ar1_rolling252_huber_long"]
    return [f"{m}{suffix}" for m in ["convlstm", "cnn_conv_head", "ar1_rolling252_huber"]]


def comb(scheme: str, suffix: str) -> str:
    return f"comb_{scheme}{suffix}"


def window_errors(surface: str, suffix: str, start: str, end: str) -> dict[str, pd.DataFrame]:
    names = [f"persistence{suffix}", *member_names(suffix), *(comb(s, suffix) for s in SCHEMES)]
    preds = {name: load_run(RUNS / name)[0] for name in names}
    if suffix == "_long" and start == WINDOWS[PRIMARY][2]:  # guard: equal weights = plain mean
        days = preds[names[0]].loc[start:end].index
        mean = sum(preds[m].loc[days] for m in member_names(suffix)) / len(member_names(suffix))
        np.testing.assert_allclose(preds[comb("equal", suffix)].loc[days], mean, rtol=0, atol=1e-12)
    preds = select_days(preds, pd.Timestamp(start), pd.Timestamp(end), None)
    return errors(load_surface(surface_file(surface)), preds)


def models_table(errs: dict[str, pd.DataFrame], suffix: str) -> pd.DataFrame:
    e_ref = errs[f"persistence{suffix}"]
    rows = {}
    for name, e in errs.items():
        if name == f"persistence{suffix}":
            continue
        dm_t, dm_p = dm_absolute(e_ref, e)
        rows[name] = {
            "mae": e.abs().to_numpy().mean(),
            "vs_persistence": relative_mae(e_ref, e),
            "dm_t": dm_t,
            "dm_p": dm_p,
            "cw_p": clark_west(e_ref, e)[1],
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def primary_table(errs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    e_ref = errs["persistence_long"]
    tests = {
        "H1 equal vs ConvLSTM": ("convlstm_long", comb("equal", "_long")),
        "H2a skill vs equal": (comb("equal", "_long"), comb("skill", "_long")),
        "H2b winner vs equal": (comb("equal", "_long"), comb("winner", "_long")),
        "H2c skill_cell vs equal": (comb("equal", "_long"), comb("skill_cell", "_long")),
    }
    rows = {}
    for label, (base, challenger) in tests.items():
        test = equivalence(e_ref, errs[base], errs[challenger], margin=MARGIN)
        dm_t, dm_p = dm_absolute(errs[base], errs[challenger])  # t > 0: challenger better
        rows[label] = {**test, "dm_t": dm_t, "dm_p": dm_p}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["holm_p"] = multipletests(table["dm_p"], method="holm")[1]
    table["final"] = [final_verdict(v, p) for v, p in zip(table["verdict"], table["holm_p"], strict=True)]
    return table


def final_verdict(interval_verdict: str, holm_p: float) -> str:
    """The pre-registered rule: a material difference also needs Holm p < 0.05."""
    if interval_verdict == "equivalent":
        return "equivalent"
    if interval_verdict == "twin better" and holm_p < 0.05:
        return "challenger better"
    if interval_verdict == "twin worse" and holm_p < 0.05:
        return "challenger worse"
    return "indeterminate"


def by_tenor(errs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    keep = ["persistence_long", "convlstm_long", *(comb(s, "_long") for s in SCHEMES)]
    mae = mae_by_tenor({k: errs[k] for k in keep})
    return mae.drop(index="persistence_long") / mae.loc["persistence_long"] - 1


def weight_tables() -> dict[str, pd.DataFrame]:
    """Descriptive weights over the refits inside the primary window (recomputed, deterministic)."""
    _, _, start, end = WINDOWS[PRIMARY]
    names = member_names("_long")
    frames, _ = load_members(RUNS, [*names, "persistence_long"])
    reference = frames.pop("persistence_long")
    actual = load_surface(surface_file("spx_v2"))
    weights = {s: combination_weights(actual, frames, reference, s).loc[start:end] for s in SCHEMES[1:]}
    first_cell = reference.columns[0]
    skill = pd.DataFrame({m: weights["skill"][(m, *first_cell)] for m in names})
    winner = pd.DataFrame({m: weights["winner"][(m, *first_cell)] for m in names})
    cell = weights["skill_cell"].mean().unstack("moneyness")
    return {
        "weights_skill_by_year": skill.groupby(skill.index.year).mean(),
        "winner_share": winner.mean().to_frame("share_of_months"),
        "weights_cell": cell,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        for label, (surface, suffix, start, end) in WINDOWS.items():
            errs = window_errors(surface, suffix, start, end)
            n_days = len(next(iter(errs.values())))
            table = models_table(errs, suffix)
            table.to_csv(OUT / f"models_{label.replace(' ', '_')}.csv")
            print(f"{label}: {n_days} days\n{table.round(4)}\n")
            if label == PRIMARY:
                primary = primary_table(errs)
                primary.to_csv(OUT / "primary.csv")
                print(f"Primary tests (margin ±{MARGIN:.1%} of persistence MAE):\n{primary.round(4)}\n")
                tenor = by_tenor(errs)
                tenor.to_csv(OUT / "by_tenor.csv")
                print(f"Relative MAE vs persistence by tenor:\n{tenor.round(4)}\n")
        for name, table in weight_tables().items():
            table.to_csv(OUT / f"{name}.csv")
            print(f"{name}:\n{table.round(3)}\n")


if __name__ == "__main__":
    main()
