"""How predictable is the size of tomorrow's change of the surface? (pre-registered 2026-12-21).

    uv run python scripts/change_size.py --net 2008 2012   # network scales of those test years
    uv run python scripts/change_size.py                   # everything else, once the shards exist

Ladder of scale models, each adding one thing: rolling empirical quantiles (``const``), an EWMA of
``|y|`` (``ewma``), a log-linear model on several EWMAs and the level (``har``), the same with index
and calendar inputs (``har_x``) and a ConvLSTM correction (``net``). Primary: CRPS on SPX 2009-2026,
Holm over the four steps, differences in % of the CRPS of ``const``, margin 0.3 %. Tables go to
``runs/_change_size/``. Nothing dated on or after the hold-out start is read.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from volsurf import change_size as cs
from volsurf.data import load_surface, surface_file
from volsurf.diagnostics import block_bootstrap_ratio, state_instrument
from volsurf.features import load_event_schedule
from volsurf.io import load_run
from volsurf.metrics import diebold_mariano
from volsurf.straddle_monthly import HOLDOUT_START, VISIT2

RUNS = Path(__file__).resolve().parents[1] / "runs"
OUT = RUNS / "_change_size"
MARGIN = 0.003
# market: (first out-of-sample day, first evaluated day, point forecast)
MARKETS = {
    "spx": ("2008-01-01", "2009-01-01", "convlstm_long"),
    "ndx": ("2013-01-01", "2014-01-01", "convlstm_ndx"),
    "rut": ("2013-01-01", "2014-01-01", "convlstm_rut"),
}
STEPS = {
    "S1 ewma vs const": ("const", "ewma"),
    "S2 har vs ewma": ("ewma", "har"),
    "S3 har_x vs har": ("har", "har_x"),
    "S4 net vs har_x": ("har_x", "net"),
}
LADDER = ["const", "level", "ewma", "har", "har_x", "net"]
ALL_LEVELS = np.concatenate([cs.LEVELS, cs.TAILS])


def load_inputs(market: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Surface, own inputs and own + index inputs of ``market`` (SPX prices for every market)."""
    surface = load_surface(surface_file(f"{market}_v2"))
    prices = pd.read_csv(VISIT2 / "new_SPX_OHLCV.csv", parse_dates=["date"], index_col="date").sort_index()
    prices = prices[prices.index < HOLDOUT_START]
    own = cs.own_inputs(surface)
    return surface, own, cs.with_market(own, cs.market_inputs(prices, surface.index))


def run_net(first: int, end: int) -> None:
    surface, _, X = load_inputs("spx")
    scale, log = cs.walk_forward_net(surface, X, pd.Timestamp(f"{first}-01-01"), pd.Timestamp(f"{end}-01-01"))
    scale.to_pickle(OUT / f"net_{first}.pkl")
    (OUT / f"net_{first}.json").write_text(json.dumps(log))


def fitted_scale(args: tuple[str, str]) -> pd.DataFrame:
    market, model = args
    surface, own, own_x = load_inputs(market)
    X = own if model == "har" else own_x
    return cs.walk_forward_scale(X, surface.diff(), pd.Timestamp(MARKETS[market][0]))


def score(args: tuple) -> dict[str, np.ndarray]:
    """Quantile scores of one model on the evaluated days."""
    changes, scale, first, window, centre = args
    q = cs.filtered_quantiles(changes - centre, scale, first, ALL_LEVELS, window)[first:]
    y = (changes - centre)[first:]
    n = len(cs.LEVELS)
    return {
        "crps": cs.crps(y, q[..., :n]),
        "tail": cs.pinball(y, q[..., n:], cs.TAILS).mean(axis=-1),
        "inside": (y >= q[..., 0]) & (y <= q[..., n - 1]),
        "width": q[..., n - 1] - q[..., 0],
    }


def scales(market: str, fitted: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Changes and scales on the out-of-sample days where the whole grid is known."""
    surface = load_surface(surface_file(f"{market}_v2"))
    y = surface.diff()
    s = {
        "level": surface.shift(1),
        "ewma": cs.ewma_abs(y, cs.EWMA_DECAY).shift(1),
        "mean252": y.abs().rolling(252, min_periods=126).mean().shift(1),
        **{m: fitted[(market, m)] for m in ("har", "har_x")},
    }
    if market == "spx":
        s["net"] = pd.concat([pd.read_pickle(p) for p in sorted(OUT.glob("net_*.pkl"))])
    days = y.index[y.index >= pd.Timestamp(MARKETS[market][0])]
    ok = np.isfinite(y.loc[days]).all(axis=1)
    for f in s.values():
        ok &= np.isfinite(f.reindex(days)).all(axis=1)
    print(f"{market}: {len(days)} out-of-sample days, {int((~ok).sum())} without a complete grid")
    days = days[ok]
    return y.loc[days], {k: f.loc[days] for k, f in s.items()}


def verdict(lo: float, hi: float, p: float) -> str:
    if -MARGIN <= lo and hi <= MARGIN:
        return "equivalent"
    if hi < -MARGIN and p < 0.05:
        return "better"
    if lo > MARGIN and p < 0.05:
        return "worse"
    return "indeterminate"


def steps_table(daily: dict[str, np.ndarray], steps: dict) -> pd.DataFrame:
    rows = {}
    for label, (base, new) in steps.items():
        diff, lo, hi = block_bootstrap_ratio(daily[new] - daily[base], daily["const"])
        t, p = diebold_mariano(pd.DataFrame(daily[base]), pd.DataFrame(daily[new]), "absolute")
        rows[label] = {"diff": diff, "lo": lo, "hi": hi, "dm_t": t, "p": p}
    out = pd.DataFrame(rows).T
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    out["verdict"] = [verdict(*r) for r in out[["lo", "hi", "p_holm"]].to_numpy()]
    return out


def show(title: str, table: pd.DataFrame, digits: int = 4) -> None:
    print(f"\n== {title} ==\n{table.to_string(float_format=lambda v: f'{v:.{digits}f}')}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, k) for m in MARKETS for k in ("har", "har_x")]
    with ProcessPoolExecutor(6) as pool:
        fitted = dict(zip(jobs, pool.map(fitted_scale, jobs), strict=True))
        for market, (_, start, point_run) in MARKETS.items():
            y, s = scales(market, fitted)
            first = int(y.index.searchsorted(pd.Timestamp(start)))
            days, Y = y.index[first:], y.to_numpy()
            surface = load_surface(surface_file(f"{market}_v2"))
            point = load_run(RUNS / point_run)[0] - surface.shift(1)
            f = point.reindex(y.index).to_numpy()
            f = np.where(np.isfinite(f).all(axis=1)[:, None], f, 0.0)
            zero, one = np.zeros_like(Y), np.ones_like(Y)
            tasks = {"const": (Y, one, first, 252, zero)}
            tasks |= {k: (Y, s[k].to_numpy(), first, None, zero) for k in LADDER if k in s}
            best = "net" if "net" in s else "har_x"
            tasks["const+point"] = (Y, one, first, 252, f)
            tasks[f"{best}+point"] = (Y, s[best].to_numpy(), first, None, f)
            res = dict(zip(tasks, pool.map(score, tasks.values()), strict=True))
            daily = {k: r["crps"].mean(axis=1) for k, r in res.items()}
            pd.DataFrame(daily, index=days).to_pickle(OUT / f"daily_crps_{market}.pkl")
            print(f"\n######## {market.upper()}: {len(days)} days, {days[0].date()} to {days[-1].date()}")

            size, sc = np.abs(Y[first:]), {k: v.to_numpy()[first:] for k, v in s.items()}
            sc["const"] = sc.pop("mean252")
            ref = daily["const"].mean()
            state = state_instrument(surface).reindex(days)
            tercile = pd.qcut(state.rank(method="first"), 3, labels=["low", "mid", "high"]).to_numpy()
            rows = {}
            for k, r in res.items():
                row = {
                    "crps": daily[k].mean(),
                    "vs_const": daily[k].mean() / ref - 1,
                    "tail": r["tail"].mean(),
                }
                row |= {"cover90": r["inside"].mean(), "width90": r["width"].mean()}
                row |= {f"cover90_{b}": r["inside"][tercile == b].mean() for b in ("low", "mid", "high")}
                if k in sc:
                    row["qlike"] = (np.log(sc[k]) + size / sc[k]).mean() if k != "level" else np.nan
                    sse = ((size - sc[k]) ** 2).sum() if k != "level" else np.nan
                    row["r2_size"] = 1 - sse / ((size - sc["const"]) ** 2).sum()
                rows[k] = row
            show("Scores", pd.DataFrame(rows).T)
            err2, base2 = ((Y - f)[first:] ** 2).sum(), (Y[first:] ** 2).sum()
            err1, base1 = np.abs((Y - f)[first:]).sum(), size.sum()
            size1 = np.abs(size - sc["const"]).sum()
            print(f"direction ({point_run}): R2 {1 - err2 / base2:.4f}, MAE gain {1 - err1 / base1:.4f}")
            gain = 1 - np.abs(size - sc[best]).sum() / size1
            print(f"size ({best}): MAE gain over the 252-day mean {gain:.4f}")

            steps = {k: v for k, v in STEPS.items() if v[1] in res}
            show("Steps" + (" (primary)" if market == "spx" else " (descriptive)"), steps_table(daily, steps))
            names = [k for k in LADDER if k in res]
            tenor = y.columns.get_level_values("tenor")
            cells = pd.DataFrame({k: res[k]["crps"].mean(axis=0) for k in names}, index=y.columns)
            by = cells.groupby(tenor, sort=False).mean()
            show("CRPS vs const by tenor", by.div(by["const"], axis=0) - 1)
            year = pd.DataFrame({k: daily[k] for k in names}, index=days).groupby(days.year).mean()
            show("CRPS vs const by year", year.div(year["const"], axis=0) - 1)
            ends = np.arange(118, len(days), 5)
            roll = {
                k: np.array(
                    [daily[k][e - 118 : e].mean() / daily["const"][e - 118 : e].mean() - 1 for e in ends]
                )
                for k in names[1:]
            }
            show(
                "118-day windows: share better than const, 10/50/90 % quantiles of the difference",
                pd.DataFrame(
                    {k: [(v < 0).mean(), *np.quantile(v, [0.1, 0.5, 0.9])] for k, v in roll.items()},
                    index=["share", "q10", "q50", "q90"],
                ).T,
            )
            if market == "spx":
                events = load_event_schedule()
                rows = {}
                recent = days >= pd.Timestamp("2019-01-01")
                for name in ("fomc", "cpi", "nfp"):
                    on = days.isin(events.loc[events["event"] == name, "date"]) & recent
                    rows[name] = {"days": int(on.sum())}
                    for k in ("ewma", "har_x", "net"):
                        ratio = (size / sc[k])[:, tenor == "30DAY"].mean(axis=1)
                        rows[name][k] = ratio[on].mean() / ratio[recent & ~on].mean()
                show(
                    "30-day size / forecast on event days relative to other days (2019-)",
                    pd.DataFrame(rows).T,
                )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--net"]:
        OUT.mkdir(parents=True, exist_ok=True)
        run_net(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
