"""Mega-cap earnings and the SPX surface (phase 1, pre-registered): event study and forecast errors.

O1: change of the surface on reaction days vs other days, standardised by the ex-ante activity,
2005-2020. O2: the long ConvLSTM's error (actual - forecast) on reaction days vs other days,
2008-2020. Differences from a regression on a reaction-day dummy with Newey-West errors (5 lags).
Writes tables to runs/_diagnostics_events/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import state_instrument
from volsurf.events import load_earnings, reaction_counts
from volsurf.io import load_run

OUT = Path("runs/_diagnostics_events")
POINTS = [("30DAY", 100.0), ("60DAY", 100.0), ("3MTH", 100.0), ("30DAY", 90.0)]


def difference(y: pd.Series, event: pd.Series) -> dict:
    """Mean of ``y`` on event and other days, their difference and its Newey-West p-value."""
    ok = y.notna()
    y, event = y[ok], event[ok].astype(float)
    fit = sm.OLS(y.to_numpy(), sm.add_constant(event.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {
        "n_event": int(event.sum()),
        "n_other": int((event == 0).sum()),
        "mean_event": float(y[event == 1].mean()),
        "mean_other": float(y[event == 0].mean()),
        "difference": float(fit.params[1]),
        "t": float(fit.tvalues[1]),
        "p": float(fit.pvalues[1]),
    }


def table(values: dict[tuple, pd.Series], event: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {f"{t} {m:g}": difference(v, event.reindex(v.index)) for (t, m), v in values.items()}
    ).T


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    surface = load_surface(surface_file("spx_v2"))
    counts = reaction_counts(load_earnings(), surface.index)
    event = (counts > 0).astype(int)
    change = surface.diff()
    lines = []

    def report(title: str, frame: pd.DataFrame) -> None:
        lines.append(f"{title}\n{frame.round(4).to_string()}\n")

    for label, start, end in [
        ("2005-2020", "2005-01-01", "2020-12-31"),
        ("2013-2020", "2013-01-01", "2020-12-31"),
    ]:
        window = slice(start, end)
        standardised = {p: (change[p] / state_instrument(surface, point=p))[window] for p in POINTS}
        raw = {p: change[p][window] for p in POINTS}
        report(f"O1 standardised change, {label}", table(standardised, event))
        report(f"O1 raw change (vol points), {label}", table(raw, event))

    preds, _ = load_run(Path("runs/convlstm_long"))
    for label, start, end in [
        ("2008-2020", "2008-01-01", "2020-12-31"),
        ("2013-2020", "2013-01-01", "2020-12-31"),
    ]:
        errors = {p: (surface[p].reindex(preds.index) - preds[p])[start:end] for p in POINTS}
        report(f"O2 ConvLSTM error actual - forecast (vol points), {label}", table(errors, event))
        absolute = {p: e.abs() for p, e in errors.items()}
        report(f"O2 ConvLSTM absolute error (vol points), {label}", table(absolute, event))

    # dose-response and event-time path of the standardised ATM 30-day change, 2005-2020
    atm = (change[POINTS[0]] / state_instrument(surface))["2005":"2020"]
    dose = atm.groupby(counts.reindex(atm.index).clip(upper=2)).agg(["count", "mean", "sem"])
    report("O1 dose-response (0, 1, 2+ reactions), standardised ATM 30-day change, 2005-2020", dose)
    days = atm.index[event.reindex(atm.index) == 1]
    position = atm.index.get_indexer(days)
    path = {k: atm.iloc[[i + k for i in position if 0 <= i + k < len(atm)]].mean() for k in range(-5, 6)}
    report(
        "O1 mean standardised ATM 30-day change by day relative to the reaction day, 2005-2020",
        pd.Series(path, name="mean").to_frame(),
    )

    text = "\n".join(lines)
    (OUT / "event_study.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    np.seterr(divide="ignore", invalid="ignore")
    main()
