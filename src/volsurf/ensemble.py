"""Equal- or weighted-average ensembles of saved runs (no refitting)."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from volsurf.data import DEFAULT_SURFACE
from volsurf.io import load_run, validate_run_name


def load_members(runs_dir: Path, members: list[str]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """The saved forecasts of ``members`` found in ``runs_dir``, in order, and their provenance.

    All members must share the index and columns (same order) of the first one, else
    ``ValueError`` naming the offending member. Members must also agree on ``include_holdout``
    and ``surface`` (from ``meta.json``; runs saved before surfaces were named used ``spx_v1``) and
    on ``test_start`` (from ``config.toml``), else ``ValueError``. Returns the forecasts by name and
    ``{"name", "commit", "timestamp", "include_holdout", "surface", "test_start"}`` for each
    member, in order.
    """
    if not members:
        raise ValueError("an ensemble needs at least one member (members is empty)")
    frames: dict[str, pd.DataFrame] = {}
    info: list[dict] = []
    for name in members:
        preds, meta = load_run(runs_dir / validate_run_name(name))
        if frames:
            first_name, first = next(iter(frames.items()))
            if not preds.index.equals(first.index):
                raise ValueError(f"member {name!r} has a different index from {first_name!r}")
            if not preds.columns.equals(first.columns):
                raise ValueError(f"member {name!r} has different columns from {first_name!r}")
        frames[name] = preds
        test_start = tomllib.loads((runs_dir / name / "config.toml").read_text()).get("test_start")
        info.append(
            {
                "name": name,
                "commit": meta.get("commit"),
                "timestamp": meta.get("timestamp"),
                "include_holdout": bool(meta.get("include_holdout", False)),
                "surface": meta.get("surface", DEFAULT_SURFACE),
                "test_start": None if test_start is None else str(test_start),
            }
        )
        for key in ("include_holdout", "surface", "test_start"):
            if info[-1][key] != info[0][key]:
                raise ValueError(
                    f"member {name!r} has {key}={info[-1][key]!r} but {info[0]['name']!r} "
                    f"has {info[0][key]!r}; ensemble members must agree"
                )
    return frames, info


def average_runs(
    runs_dir: Path, members: list[str], weights: list[float] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Weighted average of the saved forecasts of ``members`` found in ``runs_dir``.

    Weights default to equal; they must be non-negative, one per member, and sum to 1. The
    members are loaded and checked by ``load_members`` (same errors). Returns the averaged
    forecast and the members' provenance from ``load_members``.
    """
    if not members:
        raise ValueError("an ensemble needs at least one member (members is empty)")
    if weights is None:
        weights = [1 / len(members)] * len(members)
    if len(weights) != len(members):
        raise ValueError(f"weights has {len(weights)} entries for {len(members)} members")
    if any(w < 0 for w in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError(f"weights must be non-negative and sum to 1, got {weights}")

    frames, info = load_members(runs_dir, members)
    total = sum(frames[name] * weight for name, weight in zip(members, weights, strict=True))
    assert isinstance(total, pd.DataFrame)
    return total, info
