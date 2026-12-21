"""Do the flat-extrapolated wings of OVDV matter? (pre-registered 2026-12-21).

Compares each network with its twin trained without flat points in the loss
(``skip_flat_targets``), point by point. A point is *clean* on day ``t`` when it is finite and not
flat (``flat_wing_mask``) on ``t-1`` and ``t``. Primary: ConvLSTM on clean points, SPX 2008-2026,
``(MAE_twin - MAE_base) / MAE_persistence``, blocks of 21 days, margin 0.3 %.

    uv run python scripts/flat_wings.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.data import flat_mask_file, load_flat_mask, load_surface, surface_file
from volsurf.diagnostics import block_bootstrap_means, equivalence_verdict
from volsurf.io import load_run

RUNS = Path(__file__).resolve().parents[1] / "runs"
MARGIN = 0.003
PAIRS = {
    "ConvLSTM": ("convlstm_long", "convlstm_long_noflat"),
    "CNN": ("cnn_conv_head_long", "cnn_conv_head_long_noflat"),
}


def show(title: str, table: pd.DataFrame, digits: int = 4) -> None:
    print(f"\n== {title} ==\n{table.to_string(float_format=lambda v: f'{v:.{digits}f}')}")


def main() -> None:
    actual = load_surface(surface_file("spx_v2"))
    flat = load_flat_mask(flat_mask_file("spx_v2")).reindex_like(actual).fillna(False).astype(bool)
    runs = {n: load_run(RUNS / n)[0][actual.columns] for pair in PAIRS.values() for n in pair}
    days = runs["convlstm_long"].index
    known = actual.notna() & actual.shift(1).notna()
    touched = (flat | flat.shift(1, fill_value=False)) & known
    known, touched = known.loc[days], touched.loc[days]
    for p in runs.values():
        known &= p.reindex(days).notna()
    clean = known & ~touched

    share = touched.mean()
    show("Share of days with a flat point at t-1 or t, by point (%)", 100 * share.unstack("moneyness"), 1)
    by_year = touched.groupby(days.year).mean().mean(axis=1)
    show("Share of flat points by year (%)", 100 * by_year.to_frame("flat"), 1)
    print(f"\nflat points: {int(touched.to_numpy().sum())} of {int(known.to_numpy().sum())}")

    err = {"persistence": (actual - actual.shift(1)).loc[days].abs()}
    err |= {n: (actual.loc[days] - p.reindex(days)).abs() for n, p in runs.items()}
    windows = {"2008-2026": days >= days[0], "2010-2026": days >= pd.Timestamp("2010-01-01")}
    rows = {}
    for window, inside in windows.items():
        for subset, mask in (("clean", clean), ("flat", touched & known), ("all", known)):
            # daily sums over the subset; the ratios are taken after resampling whole days
            total = {n: e.where(mask).sum(axis=1)[inside].to_numpy() for n, e in err.items()}
            for model, (base, twin) in PAIRS.items():
                x = np.column_stack([total["persistence"], total[base], total[twin]])
                point, lo, hi = block_bootstrap_means(x, lambda m: (m[2] - m[1]) / m[0])
                rows[(window, subset, model)] = {
                    "points": int(mask[inside].to_numpy().sum()),
                    "base_vs_pers": x[:, 1].sum() / x[:, 0].sum() - 1,
                    "twin_vs_pers": x[:, 2].sum() / x[:, 0].sum() - 1,
                    "diff": point,
                    "lo": lo,
                    "hi": hi,
                    "verdict": equivalence_verdict(lo, hi, MARGIN),
                }
    show("Twin without flat targets vs base (primary: 2008-2026, clean, ConvLSTM)", pd.DataFrame(rows).T)


if __name__ == "__main__":
    main()
