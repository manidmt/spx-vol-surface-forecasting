"""Pre-registered mark-noise diagnostic (plan of 2026-12-14): no P&L.

How much of the forecasts' predictive covariance with the OVDV mark change, with the mark tracking
a listed contract, survives on the quoted implied vol change of that same contract:
``R = Cov(f, dc) / Cov(f, dm)``. Prints, in this order:

1. sample construction (rows kept and dropped at each step, quote-error exclusions);
2. the AR(1) control on the primary sample (expected R about 0 or undefined);
3. the primary verdict (ConvLSTM, sample P: SPXW ~30D ATM one-day trades, 2021-01 to 2026-09);
4. every model on every sample (P; S1 SPX 3M monthly rolls 2008-2020 and 2021-2026; S2 SPX 6M
   2008-2026; S3 SPX short leg ~1M 2008-2020; S4 SPX ~30D weekly panels 2021-2026);
5. sensitivities: no quote-error filter, Bloomberg IVOL_MID clock (P only) and, not in the plan,
   a flat 30D vol below 30 days to show what the no-extrapolation rule drops.

Per-row frames go to ``reports/mark_noise/``. Nothing dated on or after the hold-out start is read.

    uv run python scripts/mark_noise.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from volsurf import mark_noise as mn
from volsurf import straddle_monthly as sm
from volsurf import straddle_weekly as sw
from volsurf.bbg_history import load_tables, option_frame
from volsurf.data import load_surface, surface_file
from volsurf.io import load_run
from volsurf.straddles import load_quotes, quote_implied_vols, straddle_trades

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "mark_noise"

MODELS = {
    "CL": "convlstm_long",
    "CNN": "cnn_conv_head_long",
    "LIN": "cnn_linear_long",
    "AR1": "ar1_rolling252_huber_long",
    "COMB": "comb_equal_long",
}
SHORT_LEG = sm.Tenor(35, 35, 70, ("30DAY", 100.0))  # first monthly at >= 35 days, as the 1M leg of §19
N_BOOT, SEED = 10_000, 0
SAMPLES = {  # name: (description, bootstrap block, unit kind)
    "P": ("SPXW ~30D ATM one-day trades, entries 2021-01..2026-09", 10, "sessions"),
    "S1a": ("SPX 3M monthly rolls, entries 2008-01..2020-12, every holding day", 3, "rolls"),
    "S1b": ("SPX 3M monthly rolls, entries 2021-01..2026-08, every holding day", 3, "rolls"),
    "S2": ("SPX 6M monthly rolls, entries 2008-01..2026-08, every holding day", 3, "rolls"),
    "S3": ("SPX short leg ~1M (35-70 days), entries 2008-01..2020-12, every holding day", 3, "rolls"),
    "S4": ("SPX ~30D weekly panels 12_SPX_*, weeks 2021-01..2026-09, every holding day", 10, "sessions"),
}


# ---------------------------------------------------------------------------------------------
# Observations per sample
# ---------------------------------------------------------------------------------------------


def primary_obs(actual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Sample P on the 17:00 quote mids and on Bloomberg's IVOL_MID (clock sensitivity)."""
    q = load_quotes()
    q = q[q["date"] < sm.HOLDOUT_START]
    trades = straddle_trades(q, calendar=actual.index)
    p = trades.index.to_period("M")
    trades = trades[(p >= pd.Period("2021-01", "M")) & (p <= pd.Period("2026-09", "M"))]
    info = {"entry_days": len(trades), "missing_exit": int(trades["missing_exit"].sum())}
    trades = trades[~trades["missing_exit"].astype(bool)]
    trades = trades.join(quote_implied_vols(trades))
    base = pd.DataFrame(
        {
            "date": trades.index,
            "next": pd.DatetimeIndex(trades["exit"]),
            "expiry": pd.DatetimeIndex(trades["expiry"]),
            "strike": trades["strike"].astype(float).to_numpy(),
            "unit": trades.index,
        }
    )
    mids = base.assign(iv0=trades["qiv0"].to_numpy(), iv1=trades["qiv1"].to_numpy())
    ivol = base.assign(iv0=trades["iv0"].astype(float).to_numpy(), iv1=trades["iv1"].astype(float).to_numpy())
    return mids, ivol, info


def roll_obs(chain, close, rate, tenor: sm.Tenor, first: str, last: str) -> tuple[pd.DataFrame, dict]:
    """Every consecutive pair of valid days of every ``ok`` roll; unit = roll entry date."""
    rolls = sm.build_rolls(chain, close, rate, tenor, first, last)
    ok = rolls[rolls["status"] == "ok"]
    parts = []
    for entry, r in ok.iterrows():
        legs = sm.legs_frame(chain, r["expiry"], r["strike"], entry, r["exit"])
        path = sm.value_path(legs, rate.reindex(legs.index), r["expiry"], r["strike"])
        parts.append(mn.path_pairs(path, r["expiry"], r["strike"], unit=entry))
    info = {
        "rolls": len(rolls),
        "rolls_ok": len(ok),
        **{f"roll_{k}": v for k, v in rolls["status"].value_counts().items()},
    }
    return pd.concat(parts, ignore_index=True), info


def weekly_obs(tables: dict, chain, calendar, rate) -> tuple[pd.DataFrame, dict]:
    """Every consecutive pair of valid days of every ``ok`` SPX weekly panel; unit = session."""
    q, e = tables["quotes"], tables["quote_errors"]
    sel_q, sel_e = q[q["sheet"].str.startswith("12_SPX")], e[e["sheet"].str.startswith("12_SPX")]
    weeks = sw.requested_weeks(sel_q, sel_e)
    p = weeks["req_from"].dt.to_period("M")
    weeks = weeks[(p >= pd.Period("2021-01", "M")) & (p <= pd.Period("2026-09", "M"))].reset_index(drop=True)
    built = sw.build_weeks(weeks, chain, calendar, rate)
    ok = built[built["status"] == "ok"]
    parts = []
    for w in ok.itertuples(index=False):
        legs = sm.legs_frame(chain, w.expiry, w.strike, w.entry, w.exit)
        path = sm.value_path(legs, rate.reindex(legs.index), w.expiry, w.strike)
        parts.append(mn.path_pairs(path, w.expiry, w.strike, unit=None))
    obs = pd.concat(parts, ignore_index=True)
    obs["unit"] = obs["date"]
    info = {
        "weeks": len(built),
        "weeks_ok": len(ok),
        **{f"week_{k}": v for k, v in built["status"].value_counts().items()},
    }
    return obs, info


# ---------------------------------------------------------------------------------------------
# Estimation and printing
# ---------------------------------------------------------------------------------------------

_COUNTS: dict = {}


def counts_for(n_units: int, block: int) -> np.ndarray:
    key = (n_units, block)
    if key not in _COUNTS:
        _COUNTS[key] = mn.block_counts(n_units, block, N_BOOT, SEED)
    return _COUNTS[key]


def estimate(frame: pd.DataFrame, model: str, block: int) -> dict:
    units, sums = mn.unit_sums(frame, f"f_{model}")
    res = mn.summarize(sums, counts_for(len(units), block))
    res["units"] = len(units)
    res["reading"] = mn.read_r(res["beta_m"], res["R"])
    return res


def ci(d: dict) -> str:
    return f"{d['est']:+.3f} [{d['lo']:+.3f}; {d['hi']:+.3f}]"


def tables(results: dict[str, dict]) -> str:
    """Three tables (covariance ratio, MAE and capture, gap) for ``{label: estimate}``."""
    a, b, c = {}, {}, {}
    for label, r in results.items():
        a[label] = {
            "n": int(r["n"]["est"]),
            "units": r["units"],
            "beta_m": ci(r["beta_m"]),
            "beta_c": ci(r["beta_c"]),
            "R": ci(r["R"]),
            "R_nan_boot": f"{r['R']['nan_share']:.3f}",
            "reading": r["reading"],
        }
        b[label] = {
            "G_m": ci(r["G_m"]),
            "G_c": ci(r["G_c"]),
            "cap_m": ci(r["cap_m"]),
            "cap_c": ci(r["cap_c"]),
        }
        c[label] = {
            "dm_on_g": ci(r["gap_m"]),
            "dc_on_g": ci(r["gap_c"]),
            "f_on_g": ci(r["gap_f"]),
            "R_orth": ci(r["R_orth"]),
        }
    return "\n\n".join(pd.DataFrame(x).T.to_string() for x in (a, b, c))


def describe(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "from": frame["date"].min().date(),
        "to": frame["next"].max().date(),
        "tau0_median": frame["tau0"].median(),
        "x0_median": round(frame["x0"].median(), 2),
        "corr_dm_dc": round(frame["dm"].corr(frame["dc"]), 3),
        "sd_dm": round(frame["dm"].std(), 3),
        "sd_dc": round(frame["dc"].std(), 3),
        "mean_dm": round(frame["dm"].mean(), 3),
        "mean_dc": round(frame["dc"].mean(), 3),
        "mean_g": round(frame["g"].mean(), 3),
        "sd_g": round(frame["g"].std(), 3),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    actual = load_surface(surface_file("spx_v2"))
    actual = actual[actual.index < sm.HOLDOUT_START]
    preds = {}
    for k, run in MODELS.items():
        p, meta = load_run(RUNS / run)
        assert meta["surface"] == "spx_v2", run
        preds[k] = p[p.index < sm.HOLDOUT_START]
    tabs = load_tables()
    close = sm.load_close("SPX", tabs["bands"])
    allq = option_frame(tabs["quotes"])
    chain = sm.valid_quotes(allq[allq["und"] == "SPX"])
    calendar = pd.DatetimeIndex(sorted(chain["date"].unique()))
    rate = sm.load_rate("USD", tabs["bands"], calendar)

    obs, info = {}, {}
    obs["P"], ivol_obs, info["P"] = primary_obs(actual)
    obs["S1a"], info["S1a"] = roll_obs(chain, close, rate, sm.TENORS["3M"], "2008-01", "2020-12")
    obs["S1b"], info["S1b"] = roll_obs(chain, close, rate, sm.TENORS["3M"], "2021-01", "2026-08")
    obs["S2"], info["S2"] = roll_obs(chain, close, rate, sm.TENORS["6M"], "2008-01", "2026-08")
    obs["S3"], info["S3"] = roll_obs(chain, close, rate, SHORT_LEG, "2008-01", "2020-12")
    obs["S4"], info["S4"] = weekly_obs(tabs, chain, calendar, rate)

    frames, raw_frames, flat_frames = {}, {}, {}
    construction = {}
    for name, o in obs.items():
        raw, counts = mn.build_frame(o, actual, close, preds)
        flat, flat_counts = mn.build_frame(o, actual, close, preds, short_flat=True)
        kept, n_large = mn.drop_large(raw)
        flat_kept, _ = mn.drop_large(flat)
        frames[name], raw_frames[name], flat_frames[name] = kept, raw, flat_kept
        construction[name] = {
            **counts,
            "large_change_excluded": n_large,
            "final": len(kept),
            "kept_if_flat_below_30D": flat_counts["kept"],
        }
        raw.to_csv(OUT / f"frame_{name}.csv", index=False)

    print("== 1. Samples ==")
    for name, (desc, block, unit) in SAMPLES.items():
        print(f"{name}: {desc}; bootstrap blocks of {block} {unit}")
        print(f"   source: {info[name]}")
    print("\nRows at each step (pairs t -> t+1; dropped in this order):")
    print(pd.DataFrame(construction).T.to_string())
    print("\nDescriptives of the final rows (vol points; tau in calendar days, x = 100 K / S_t):")
    print(pd.DataFrame({k: describe(v) for k, v in frames.items()}).T.to_string())

    block_p = SAMPLES["P"][1]
    print("\n== 2. AR(1) control, sample P (expected R about 0 or undefined) ==")
    print(tables({"AR1": estimate(frames["P"], "AR1", block_p)}))

    print("\n== 3. Primary: ConvLSTM on sample P ==")
    primary = estimate(frames["P"], "CL", block_p)
    print(tables({"CL": primary}))
    print(f"\nPre-registered reading: {primary['reading']}")

    print("\n== 4. All models by sample (secondary samples: descriptive, same labels, no verdict) ==")
    for name, (desc, block, _) in SAMPLES.items():
        print(f"\n-- {name}: {desc} --")
        print(tables({k: estimate(frames[name], k, block) for k in MODELS}))

    print("\n== 5a. Sensitivity: no |change| > 15 filter (ConvLSTM, AR1) ==")
    for name, (_, block, _) in SAMPLES.items():
        if construction[name]["large_change_excluded"] == 0:
            print(f"\n-- {name}: no rows excluded by the filter; identical to section 4 --")
            continue
        print(f"\n-- {name} --")
        print(tables({k: estimate(raw_frames[name], k, block) for k in ("CL", "AR1")}))

    print("\n== 5b. Sensitivity: contract IV from Bloomberg IVOL_MID (pre-close snapshot), sample P ==")
    ivol_raw, ivol_counts = mn.build_frame(ivol_obs, actual, close, preds)
    ivol, ivol_large = mn.drop_large(ivol_raw)
    print(f"rows: {ivol_counts}; large-change excluded {ivol_large}")
    print(f"descriptives: {describe(ivol)}")
    print(tables({k: estimate(ivol, k, block_p) for k in MODELS}))

    print("\n== 5c. Not in the plan: flat 30D vol below 30 days (rows the no-extrapolation rule drops) ==")
    for name, (_, block, _) in SAMPLES.items():
        print(f"\n-- {name}: {len(flat_frames[name])} rows (vs {len(frames[name])}) --")
        print(tables({k: estimate(flat_frames[name], k, block) for k in ("CL", "AR1")}))


if __name__ == "__main__":
    main()
