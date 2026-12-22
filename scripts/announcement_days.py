"""Do scheduled announcements improve the forecast of the size of the change? (pre-registered 2026-12-22).

    uv run python scripts/announcement_days.py

``har_a`` multiplies the scale of ``har`` on the days of a scheduled FOMC decision, payrolls or CPI
release; ``har_ab`` also on the day after. Confirmatory sample: SPX 2009-2018 (the lead came from
2019-2026). Primary, on announcement days, Holm over two: the change is larger than ``har`` expects
(P1) and ``har_a`` has a lower CRPS than ``har`` (P2). Differences in % of the CRPS of ``const`` on the
same days, margin 0.3 %. Tables go to ``runs/_announcement_days/``. Nothing dated on or after the
hold-out start is read.
"""

from concurrent.futures import ProcessPoolExecutor

import change_size as base
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from volsurf import change_size as cs
from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import block_bootstrap_ratio
from volsurf.features import load_event_schedule
from volsurf.metrics import diebold_mariano
from volsurf.straddle_monthly import HOLDOUT_START

OUT = base.RUNS / "_announcement_days"
MODELS = ("har", "har_a", "har_ab", "placebo")
NAMES = list(cs.ANNOUNCEMENTS)
PLACEBO_SHIFT = 5


def fitted_scale(args: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Changes, flags and scale of one model on every out-of-sample day of a market."""
    market, model = args
    surface = load_surface(surface_file(f"{market}_v2"))
    assert surface.index[-1] < HOLDOUT_START
    y = surface.diff()
    flags = cs.announcement_flags(surface.index, load_event_schedule())
    used = {
        "har": None,
        "har_a": flags,
        "har_ab": cs.with_day_after(flags),
        "placebo": flags.shift(PLACEBO_SHIFT).fillna(0.0),
    }[model]
    start = pd.Timestamp(base.MARKETS[market][0])
    return y, cs.with_day_after(flags), cs.walk_forward_scale(cs.own_inputs(surface), y, start, used)


def event_ratio(ratio: np.ndarray, on: np.ndarray, n_boot=10_000, block=21, seed=0) -> dict:
    """Mean of ``ratio`` on the days ``on`` over its mean on the others, minus 1; block bootstrap."""
    n = len(on)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(n_boot, -(-n // block)))
    draws = np.empty(n_boot)
    for i, s in enumerate(starts):
        idx = (s[:, None] + np.arange(block)).ravel()[:n]
        draws[i] = ratio[idx][on[idx]].mean() / ratio[idx][~on[idx]].mean() - 1
    tail = min((draws <= 0).mean(), (draws >= 0).mean())
    lo, hi = np.quantile(draws, [0.025, 0.975])
    diff = ratio[on].mean() / ratio[~on].mean() - 1
    return {"days": int(on.sum()), "diff": diff, "lo": lo, "hi": hi, "p": max(2 * tail, 1 / n_boot)}


def crps_step(daily: dict[str, np.ndarray], old: str, new: str, on: np.ndarray) -> dict:
    """CRPS of ``new`` minus ``old`` on the days ``on``, in units of the CRPS of ``const``."""
    diff, lo, hi = block_bootstrap_ratio((daily[new] - daily[old]) * on, daily["const"] * on)
    _, p = diebold_mariano(pd.DataFrame(daily[old][on]), pd.DataFrame(daily[new][on]), "absolute")
    return {"days": int(on.sum()), "diff": diff, "lo": lo, "hi": hi, "p": p}


def with_verdict(rows: dict[str, dict]) -> pd.DataFrame:
    """Holm over the rows; the margin applies to the CRPS rows only."""
    table = pd.DataFrame(rows).T
    table["p_holm"] = multipletests(table["p"].astype(float), method="holm")[1]
    verdicts = []
    for name, r in table.iterrows():
        if name.startswith("P1"):
            v = "larger" if r["lo"] > 0 and r["p_holm"] < 0.05 else "not shown"
        else:
            v = base.verdict(r["lo"], r["hi"], r["p_holm"])
            if v in ("indeterminate", "equivalent") and r["hi"] < 0 and r["p_holm"] < 0.05:
                v += ", gain below the margin"
        verdicts.append(v)
    return table.assign(verdict=verdicts)


def tests(daily: dict, ratio: np.ndarray, flags: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Primary and secondary tables on the given days."""
    on = flags[NAMES].any(axis=1).to_numpy()
    after = flags[[f"{e}_after" for e in NAMES]].any(axis=1).to_numpy()
    primary = {
        "P1 size / har": event_ratio(ratio, on),
        "P2 har_a vs har": crps_step(daily, "har", "har_a", on),
    }
    secondary = {
        "S1 har_a vs har, all days": crps_step(daily, "har", "har_a", np.ones(len(on), bool)),
        "S2 har_ab vs har_a, day after": crps_step(daily, "har_a", "har_ab", after),
    }
    for i, e in enumerate(NAMES, start=3):
        secondary[f"S{i} har_a vs har, {e}"] = crps_step(daily, "har", "har_a", flags[e].to_numpy() == 1)
    return with_verdict(primary), with_verdict(secondary)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, k) for m in base.MARKETS for k in MODELS]
    with ProcessPoolExecutor(12) as pool:
        fitted = dict(zip(jobs, pool.map(fitted_scale, jobs), strict=True))
        tasks, frames = {}, {}
        for market, (_, start, _) in base.MARKETS.items():
            y, flags, _ = fitted[(market, "har")]
            s = {k: fitted[(market, k)][2] for k in MODELS}
            days = s["har"].index
            ok = np.isfinite(y.loc[days]).all(axis=1)
            for f in s.values():
                ok &= np.isfinite(f).all(axis=1)
            days = days[ok]
            first = int(days.searchsorted(pd.Timestamp(start)))
            Y = y.loc[days].to_numpy()
            frames[market] = (
                days[first:],
                Y[first:],
                flags.loc[days[first:]],
                {k: f.loc[days[first:]] for k, f in s.items()},
            )
            zero = np.zeros_like(Y)
            tasks[(market, "const")] = (Y, np.ones_like(Y), first, 252, zero)
            tasks |= {(market, k): (Y, s[k].loc[days].to_numpy(), first, None, zero) for k in MODELS}
        res = dict(zip(tasks, pool.map(base.score, tasks.values()), strict=True))

    for market, (days, Y, flags, s) in frames.items():
        tenor = s["har"].columns.get_level_values("tenor")
        r = {k: res[(market, k)] for k in ("const", *MODELS)}
        daily = {k: v["crps"].mean(axis=1) for k, v in r.items()}
        pd.DataFrame(daily, index=days).join(flags).to_pickle(OUT / f"daily_crps_{market}.pkl")
        ratios = np.abs(Y) / s["har"].to_numpy()
        ratio = ratios.mean(axis=1)
        all_flags = fitted[(market, "har")][1][NAMES]
        moved = all_flags.shift(PLACEBO_SHIFT).loc[days].any(axis=1).to_numpy()
        samples = {"to 2018": days < "2019", "2019 on (already seen)": days >= "2019", "all": days >= days[0]}
        for label, mask in samples.items():
            role = "CONFIRMATORY" if market == "spx" and label == "to 2018" else "descriptive"
            part, fl = {k: v[mask] for k, v in daily.items()}, flags[mask]
            span = f"{days[mask][0].date()} to {days[mask][-1].date()}"
            print(f"\n######## {market.upper()} {label}: {int(mask.sum())} days, {span} ({role})")
            primary, secondary = tests(part, ratio[mask], fl)
            base.show("Primary", primary)
            base.show("Secondary", secondary)
            on = fl[NAMES].any(axis=1).to_numpy()
            base.show(
                "Placebo: flags moved 5 sessions, on the moved days and on all days",
                pd.DataFrame(
                    {
                        "moved": crps_step(part, "har", "placebo", moved[mask]),
                        "all": crps_step(part, "har", "placebo", np.ones(len(on), bool)),
                    }
                ).T,
            )
            rows = {}
            for e in [*NAMES, *(f"{e}_after" for e in NAMES)]:
                d = fl[e].to_numpy() == 1
                other = ~fl[NAMES].any(axis=1).to_numpy()
                rows[e] = {
                    t: ratios[mask][d][:, tenor == t].mean() / ratios[mask][other][:, tenor == t].mean() - 1
                    for t in tenor.unique()
                }
            base.show(
                "Size / har relative to days without announcement, by tenor, minus 1", pd.DataFrame(rows).T
            )
            rows = {}
            for e in NAMES:
                d = fl[e].to_numpy() == 1
                for t in ("30DAY", "3MTH", "12MTH"):
                    x = Y[mask][:, tenor == t].mean(axis=1)
                    m, lo, hi = block_bootstrap_ratio(x * d, d.astype(float))
                    rows[f"{e} {t}"] = {"mean": m, "lo": lo, "hi": hi, "other days": x[~on].mean()}
            base.show("Mean signed change, vol points", pd.DataFrame(rows).T)
            rows = {}
            for k in ("const", *MODELS[:3]):
                inside, width = r[k]["inside"][mask], r[k]["width"][mask]
                rows[k] = {"cover90": inside[on].mean(), "width90": width[on].mean()}
                rows[k] |= {"cover90 other": inside[~on].mean(), "width90 other": width[~on].mean()}
                rows[k] |= {"crps": part[k][on].mean(), "crps other": part[k][~on].mean()}
            base.show("90 % band and CRPS on announcement days and others", pd.DataFrame(rows).T)
        ratio_a = np.log(s["har_a"].to_numpy() / s["har"].to_numpy())
        rows = {}
        for e in NAMES:
            alone = (flags[e] == 1) & (flags[NAMES].sum(axis=1) == 1)
            for when, d in (("first", np.flatnonzero(alone)[0]), ("last", np.flatnonzero(alone)[-1])):
                rows[f"{e} {when} {days[d].date()}"] = {t: ratio_a[d, tenor == t][0] for t in tenor.unique()}
        base.show(f"{market}: fitted log effects at the first and last announcement", pd.DataFrame(rows).T)


if __name__ == "__main__":
    main()
