"""Causal combination of saved forecasts: weights from each model's past out-of-sample errors.

The weights are recomputed on the first test day of each calendar month (``refit_schedule``, the
models' own refit calendar) from the last ``window`` *valid* test days strictly before that date.
A day is valid when the actual surface, the reference and every member are finite (all cells for
the global schemes; the cell itself for ``skill_cell``). The error of the forecast for day ``d``
is known at the close of ``d``, before any forecast made on a later refit date, so the weights use
only information available when the combined forecast is issued. With fewer than ``min_history``
valid days the weights are equal.

Schemes:
- ``equal``: 1/M for every member.
- ``skill``: ``s_i = 1 - MAE_i / MAE_ref`` over the window (all cells);
  ``w_i = max(s_i, 0) / sum_j max(s_j, 0)``; equal weights if no skill is positive.
- ``winner``: weight 1 for the lowest window MAE (first member on ties), 0 for the rest.
- ``skill_cell``: ``skill`` computed separately for each cell, with that cell's own errors.

``combine_forecasts`` applies them: a member's NaN makes the combination NaN in that cell,
whatever its weight (no renormalisation).
"""

import numpy as np
import pandas as pd

from volsurf.protocol import refit_schedule

SCHEMES = ("equal", "skill", "winner", "skill_cell")


def _validate(
    actual: pd.DataFrame,
    members: dict[str, pd.DataFrame],
    reference: pd.DataFrame,
    scheme: str,
    window: int,
    min_history: int,
) -> None:
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    if not 1 <= min_history <= window:
        raise ValueError(f"min_history must be between 1 and window ({window}), got {min_history}")
    if not members:
        raise ValueError("a combination needs at least one member (members is empty)")
    for name, frame in members.items():
        if not frame.index.equals(reference.index):
            raise ValueError(f"member {name!r} has a different index from the reference")
        if not frame.columns.equals(reference.columns):
            raise ValueError(f"member {name!r} has different columns from the reference")
    missing_days = reference.index.difference(actual.index)
    missing_cols = reference.columns.difference(actual.columns)
    if len(missing_days) or len(missing_cols):
        raise ValueError(
            f"actual misses {len(missing_days)} reference dates and {len(missing_cols)} grid points"
        )


def _shares(mae: np.ndarray, mae_ref: float, scheme: str) -> np.ndarray:
    """Member weights from window MAEs (one per member) for ``skill`` or ``winner``."""
    m = len(mae)
    if scheme == "winner":
        out = np.zeros(m)
        out[int(np.argmin(mae))] = 1.0  # argmin returns the first index on ties
        return out
    positive = np.maximum(1 - mae / mae_ref, 0.0)
    total = positive.sum()
    return positive / total if total > 0 else np.full(m, 1 / m)


def combination_weights(
    actual: pd.DataFrame,
    members: dict[str, pd.DataFrame],
    reference: pd.DataFrame,
    scheme: str,
    window: int = 252,
    min_history: int = 252,
) -> pd.DataFrame:
    """Combination weights on each refit date, by member and grid point (see the module docstring).

    ``members`` and ``reference`` are forecast frames sharing index (the test days) and columns;
    ``actual`` must cover them. Returns a frame indexed by refit date (``"refit"``) with columns
    ``(member, *grid levels)``, members in dict order; for each refit and cell the weights sum to 1.
    """
    _validate(actual, members, reference, scheme, window, min_history)
    names = list(members)
    m, n_cells = len(names), reference.shape[1]
    truth = actual.reindex(index=reference.index, columns=reference.columns).to_numpy(dtype=float)
    err_ref = np.abs(truth - reference.to_numpy(dtype=float))
    err = np.stack([np.abs(truth - members[k].to_numpy(dtype=float)) for k in names])  # (m, T, C)
    finite = np.isfinite(err_ref) & np.isfinite(err).all(axis=0)  # (T, C)
    row_ok = finite.all(axis=1)
    dates = reference.index

    refits = [r for r, _ in refit_schedule(dates, dates[0])]
    rows = []
    for refit in refits:
        before = dates < refit
        w = np.full((m, n_cells), 1 / m)
        if scheme in ("skill", "winner"):
            hist = np.flatnonzero(before & row_ok)[-window:]
            if len(hist) >= min_history:
                mae = err[:, hist, :].mean(axis=(1, 2))
                w[:] = _shares(mae, err_ref[hist].mean(), scheme)[:, None]
        elif scheme == "skill_cell":
            for c in range(n_cells):
                hist = np.flatnonzero(before & finite[:, c])[-window:]
                if len(hist) >= min_history:
                    w[:, c] = _shares(err[:, hist, c].mean(axis=1), err_ref[hist, c].mean(), "skill")
        rows.append(w.reshape(-1))

    columns = pd.MultiIndex.from_tuples(
        [
            (name, *(cell if isinstance(cell, tuple) else (cell,)))
            for name in names
            for cell in reference.columns
        ],
        names=["member", *reference.columns.names],
    )
    return pd.DataFrame(rows, index=pd.DatetimeIndex(refits, name="refit"), columns=columns)


def combine_forecasts(members: dict[str, pd.DataFrame], weights: pd.DataFrame) -> pd.DataFrame:
    """Each test day's weighted sum of the members, with the weights of its month's refit.

    ``weights`` comes from ``combination_weights`` on the same members (same order). Every day
    takes the last refit on or before it. Same index and columns as the members.
    """
    names = list(members)
    if list(weights.columns.get_level_values("member").unique()) != names:
        raise ValueError(
            f"weights are for members {list(weights.columns.get_level_values('member').unique())}, "
            f"not {names}"
        )
    first = members[names[0]]
    grid = weights.columns[weights.columns.get_level_values("member") == names[0]].droplevel("member")
    if not first.columns.equals(grid):
        raise ValueError("the members' columns differ from the grid of the weights (same order required)")
    for name in names[1:]:
        if not members[name].index.equals(first.index) or not members[name].columns.equals(first.columns):
            raise ValueError(f"member {name!r} has a different index or columns from {names[0]!r}")
    position = weights.index.searchsorted(first.index, side="right") - 1
    if (position < 0).any():
        raise ValueError("some forecast days come before the first refit date")
    w = weights.to_numpy(dtype=float).reshape(len(weights), len(names), -1)[position]  # (T, m, C)
    stacked = np.stack([members[k].to_numpy(dtype=float) for k in names], axis=1)  # (T, m, C)
    return pd.DataFrame((w * stacked).sum(axis=1), index=first.index, columns=first.columns)
