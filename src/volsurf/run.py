"""Run one experiment: ``python -m volsurf.run CONFIG [--runs-dir runs] [--holdout]``.

The config's optional ``surface`` key names the surface to forecast (see ``volsurf.data.SURFACES``;
default ``spx_v1``). It is recorded in ``meta.json``.

A neural config may instead give ``pool``, a list of two or more surfaces on the same calendar:
one network is trained on all of them (``volsurf.models.torch_base.split_surfaces``) and the run
is saved once per surface, as ``NAME_SURFACE``, each with its own ``surface`` and the ``pool`` in
``meta.json``.
"""

import argparse
import json
import shutil
import subprocess
import time
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from volsurf.combine import combination_weights, combine_forecasts
from volsurf.data import DEFAULT_SURFACE, load_surface, surface_file
from volsurf.ensemble import average_runs, load_members
from volsurf.io import save_run, validate_run_name
from volsurf.models import EXOG_KINDS, NEURAL_KINDS, build_model
from volsurf.protocol import walk_forward


def publish_run(runs_dir: Path, name: str, preds: pd.DataFrame, config: dict, meta: dict) -> Path:
    """Write a run to ``runs_dir/name`` so that a failure never leaves a mixed or partial run.

    The files are written to a hidden staging directory next to the target, which then
    replaces any previous run by renaming (the previous run is moved aside first and deleted
    only once the new one is in place). If writing fails, the staging directory is removed
    and the previous run is left untouched.
    """
    run_dir = runs_dir / validate_run_name(name)
    runs_dir.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex
    staging = runs_dir / f".{name}.staging-{tag}"
    try:
        save_run(staging, preds, config, meta)
        if run_dir.exists():
            backup = runs_dir / f".{name}.previous-{tag}"
            run_dir.rename(backup)
            try:
                staging.rename(run_dir)
            except BaseException:
                backup.rename(run_dir)
                raise
            shutil.rmtree(backup)
        else:
            staging.rename(run_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)  # only still there if something failed
    return run_dir


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value


def _split_exog(kind: str, params: dict) -> tuple[list[str] | None, dict]:
    """Split the optional ``exog`` list of input blocks off a config's model ``params``.

    Returns ``(blocks, remaining params)``, with ``blocks`` None when the config has no
    ``exog``. Raises ``ValueError`` if ``exog`` is given for a kind that does not accept it, is not a
    non-empty list of block names, or comes with an explicit ``n_exog`` (set from the panel).
    """
    if "exog" not in params:
        return None, params
    params = dict(params)
    blocks = params.pop("exog")
    if kind not in EXOG_KINDS:
        raise ValueError(f"exog is only supported by the kinds {', '.join(EXOG_KINDS)}, not {kind!r}")
    if not (isinstance(blocks, list) and blocks and all(isinstance(b, str) for b in blocks)):
        raise ValueError(f"exog must be a non-empty list of block names, got {blocks!r}")
    if "n_exog" in params:
        raise ValueError("n_exog is set from the exog panel; remove it from params")
    return blocks, params


def _check_pool(config: dict) -> list[str] | None:
    """The config's ``pool`` of surface names, or None; ``ValueError`` if it cannot be pooled."""
    if "pool" not in config:
        return None
    pool = config["pool"]
    if "surface" in config:
        raise ValueError("give either surface or pool, not both")
    if config["kind"] not in NEURAL_KINDS:
        kinds = ", ".join(NEURAL_KINDS)
        raise ValueError(f"pool is only supported by the kinds {kinds}, not {config['kind']!r}")
    if not (isinstance(pool, list) and len(pool) >= 2 and all(isinstance(n, str) for n in pool)):
        raise ValueError(f"pool must be a list of two or more surface names, got {pool!r}")
    if len(set(pool)) != len(pool):
        raise ValueError(f"pool has repeated surfaces: {pool}")
    if "exog" in config.get("params", {}):
        raise ValueError("pool cannot be combined with exog")
    for name in pool:
        surface_file(name)
    return pool


def load_pool(pool: list[str], include_holdout: bool = False) -> pd.DataFrame:
    """The surfaces in ``pool`` side by side under a leading ``surface`` column level.

    ``ValueError`` unless they all have the same dates.
    """
    surfaces = [load_surface(surface_file(name), include_holdout=include_holdout) for name in pool]
    for name, surface in zip(pool, surfaces, strict=True):
        if not surface.index.equals(surfaces[0].index):
            raise ValueError(f"surface {name!r} is not on the calendar of {pool[0]!r}")
    return pd.concat(surfaces, axis=1, keys=pool, names=["surface"])


def main(argv: list[str] | None = None) -> Path | list[Path]:
    """Walk-forward a configured model over the surface and save the run; returns its directory.

    A pooled config returns the directories of its runs, one per surface, in ``pool`` order.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--holdout", action="store_true", help="include the hold-out period")
    args = parser.parse_args(argv)

    source = args.config.read_text()
    config = tomllib.loads(source)
    try:
        name = validate_run_name(config.get("name"))
    except ValueError as err:
        parser.error(str(err))
    params = config.get("params", {})
    surface_name = config.get("surface", DEFAULT_SURFACE)
    try:
        pool = _check_pool(config)
        names = [validate_run_name(f"{name}_{s}") for s in pool] if pool else [name]
    except ValueError as err:
        parser.error(str(err))
    commit = _git_commit()  # read at launch: the tree may move on during a long run
    start = time.perf_counter()
    if config["kind"] == "ensemble":
        # Averages saved forecasts from the same runs directory; no surface or fitting needed.
        preds, members = average_runs(args.runs_dir, params["members"], params.get("weights"))
        fit_log: object = []
        holdout = members[0]["include_holdout"]
        if "surface" in config and config["surface"] != members[0]["surface"]:
            parser.error(f"surface {config['surface']!r} contradicts the members' {members[0]['surface']!r}")
        surface_name = members[0]["surface"]
        if args.holdout and not holdout:
            raise ValueError("--holdout contradicts the ensemble members, which exclude the hold-out")
        extra = {"members": members}
    elif config["kind"] == "combination":
        # Causal weights from the members' past errors (volsurf.combine); needs the actual surface.
        if len(set(params["members"])) != len(params["members"]) or params["reference"] in params["members"]:
            raise ValueError(
                f"combination members must be distinct and exclude the reference {params['reference']!r}, "
                f"got {params['members']}"
            )
        frames, info = load_members(args.runs_dir, [*params["members"], params["reference"]])
        reference = frames.pop(params["reference"])
        holdout, surface_name = info[0]["include_holdout"], info[0]["surface"]
        if "surface" in config and config["surface"] != surface_name:
            parser.error(f"surface {config['surface']!r} contradicts the members' {surface_name!r}")
        if args.holdout and not holdout:
            raise ValueError("--holdout contradicts the combination members, which exclude the hold-out")
        actual = load_surface(surface_file(surface_name), include_holdout=holdout)
        window, min_history = params.get("window", 252), params.get("min_history", 252)
        weights = combination_weights(actual, frames, reference, params["scheme"], window, min_history)
        preds = combine_forecasts(frames, weights)
        fit_log = []
        extra = {
            "members": info[:-1],
            "reference": info[-1],
            "scheme": params["scheme"],
            "window": window,
            "min_history": min_history,
        }
    else:
        blocks, params = _split_exog(config["kind"], params)
        holdout = args.holdout
        try:
            if pool:
                surface = load_pool(pool, holdout)
            else:
                surface = load_surface(surface_file(surface_name), include_holdout=holdout)
        except ValueError as err:
            parser.error(str(err))
        exog, extra = None, {}
        if blocks is not None:
            # imported here so that runs without exogenous inputs do not need the features module
            from volsurf.features import build_exog

            exog = build_exog(blocks, surface.index)
            params = {**params, "n_exog": exog.shape[1]}
            extra = {"exog": {"blocks": blocks, "features": [str(c) for c in exog.columns]}}
        model = build_model(config["kind"], name, params)
        preds = walk_forward(model, surface, pd.Timestamp(config["test_start"]), exog=exog)
        fit_log = _jsonable(model.fit_log)
    runtime = time.perf_counter() - start

    meta = {
        "commit": commit,
        "timestamp": datetime.now(UTC).isoformat(),
        "runtime_seconds": runtime,
        "include_holdout": holdout,
        "surface": surface_name,
        "fit_log": fit_log,
        **extra,
    }
    json.dumps(meta)  # fail before touching the run directory if not serialisable
    outputs = (
        [(run, preds[s], {**meta, "surface": s, "pool": pool}) for run, s in zip(names, pool, strict=True)]
        if pool
        else [(name, preds, meta)]
    )
    run_dirs = []
    for run_name, run_preds, run_meta in outputs:
        if (args.runs_dir / run_name).exists():
            print(f"Overwriting existing run {args.runs_dir / run_name}")
        run_dirs.append(publish_run(args.runs_dir, run_name, run_preds, {"source": source}, run_meta))
        print(run_dirs[-1])
    return run_dirs if pool else run_dirs[0]


if __name__ == "__main__":
    main()
