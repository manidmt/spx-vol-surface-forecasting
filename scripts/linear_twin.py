"""Linear twin of the surface CNN (pre-registered): is the non-linearity worth anything?

The twin is the same CNN with the identity in place of GELU (``activation = "identity"``): same
receptive field, seeds, Huber loss, early stopping and refits. Primary test, window B (2008-2026):
``delta = (MAE_twin - MAE_CNN) / MAE_persistence`` with a 95 % moving-block bootstrap interval
(21-day blocks, whole dates) against a ±0.3 % margin. Window A (2021-2026) and the 2008-2020
sub-period are descriptive. Writes tables to runs/_diagnostics_linear/.
"""

from pathlib import Path

import pandas as pd

from volsurf.data import DEFAULT_SURFACE, load_surface, surface_file
from volsurf.diagnostics import dm_absolute, equivalence, relative_mae
from volsurf.io import load_run
from volsurf.metrics import errors, select_days

OUT = Path("runs/_diagnostics_linear")
MARGIN = 0.003
WINDOWS = {
    "B 2008-2026": ("spx_v2", "_long", "2008-01-02", "2026-10-07"),
    "B 2008-2020": ("spx_v2", "_long", "2008-01-02", "2020-12-31"),
    "A 2021-2026": (DEFAULT_SURFACE, "", "2021-01-04", "2026-10-07"),
}


def window_tables(surface: str, suffix: str, start: str, end: str) -> tuple[pd.DataFrame, dict]:
    names = {
        "persistence": f"persistence{suffix}",
        "cnn": f"cnn_conv_head{suffix}",
        "linear": f"cnn_linear{suffix}",
        "convlstm": f"convlstm{suffix}",
    }
    preds = {key: load_run(Path("runs") / run)[0] for key, run in names.items()}
    actual = load_surface(surface_file(surface))
    preds = select_days(preds, pd.Timestamp(start), pd.Timestamp(end), None)
    errs = errors(actual, preds)
    e_ref = errs["persistence"]
    rows = {}
    for key in ["cnn", "linear", "convlstm"]:
        t, p = dm_absolute(e_ref, errs[key])
        rows[names[key]] = {
            "mae": errs[key].abs().to_numpy().mean(),
            "vs_persistence": relative_mae(e_ref, errs[key]),
            "dm_t": t,
            "dm_p": p,
        }
    t, p = dm_absolute(errs["cnn"], errs["linear"])
    test = equivalence(e_ref, errs["cnn"], errs["linear"], margin=MARGIN)
    test |= {"dm_t_twin_vs_cnn": t, "dm_p_twin_vs_cnn": p, "first_day": e_ref.index[0].date()}
    return pd.DataFrame.from_dict(rows, orient="index"), test


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tests = {}
    with pd.option_context("display.width", 200, "display.max_columns", None):
        for label, args in WINDOWS.items():
            table, test = window_tables(*args)
            tests[label] = test
            table.to_csv(OUT / f"models_{label.split()[0]}_{label.split()[1]}.csv")
            print(f"{label}: {test['n_days']} days from {test['first_day']}\n{table.round(4)}\n")
        summary = pd.DataFrame.from_dict(tests, orient="index")
        summary.to_csv(OUT / "equivalence.csv")
        print(f"Twin minus CNN, in units of persistence MAE (margin ±{MARGIN:.1%}):\n{summary.round(4)}")


if __name__ == "__main__":
    main()
