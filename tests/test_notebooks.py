"""Checks that tracked notebooks are valid JSON with raw Bloomberg outputs cleared."""

import json
import re
from pathlib import Path

import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = (
    "01_eda_series.ipynb",
    "02_baselines.ipynb",
    "03_cnn.ipynb",
    "04_surface_eda.ipynb",
    "05_surface_cnn.ipynb",
    "06_surface_plots.ipynb",
)
CLEARED_CELLS = {
    "01_eda_series.ipynb": (4, 9, 10, 11, 21),
    "04_surface_eda.ipynb": (4, 5),
}
# Remaining cells whose outputs legitimately mention calendar dates (sample ranges, info() metadata,
# or aggregate cross-surface MAE comparison tables — never raw Bloomberg IV levels/smiles).
ALLOWED_DATED_OUTPUT_CELLS = {
    "01_eda_series.ipynb": {3},
    "02_baselines.ipynb": {9},
    "03_cnn.ipynb": {9},
    "04_surface_eda.ipynb": {3},
    "05_surface_cnn.ipynb": {9},
    "06_surface_plots.ipynb": {2, 3},
}
EXPECTED_PNG_COUNTS = {
    "01_eda_series.ipynb": 12,
    "02_baselines.ipynb": 2,
    "03_cnn.ipynb": 2,
    "04_surface_eda.ipynb": 4,
    "05_surface_cnn.ipynb": 2,
    "06_surface_plots.ipynb": 8,
}
DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")


def _load(name: str) -> dict:
    return json.loads((NOTEBOOKS_DIR / name).read_text(encoding="utf-8"))


def _output_text(output: dict) -> str:
    parts: list[str] = []
    if output.get("output_type") == "stream":
        parts.append("".join(output.get("text", [])))
    data = output.get("data", {})
    for mime in ("text/plain", "text/html"):
        if mime in data:
            val = data[mime]
            parts.append("".join(val) if isinstance(val, list) else str(val))
    return "\n".join(parts)


def test_all_tracked_notebooks_are_accounted_for():
    found = tuple(sorted(p.name for p in NOTEBOOKS_DIR.glob("*.ipynb")))
    assert found == NOTEBOOKS


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_json_and_figures_preserved(name):
    nb = _load(name)
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) > 0
    png_count = sum(
        1
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
        for out in cell.get("outputs", [])
        if "image/png" in out.get("data", {})
    )
    assert png_count == EXPECTED_PNG_COUNTS[name]


@pytest.mark.parametrize("name,indices", CLEARED_CELLS.items())
def test_raw_bloomberg_output_cells_are_cleared(name, indices):
    nb = _load(name)
    for idx in indices:
        cell = nb["cells"][idx]
        assert cell["cell_type"] == "code"
        assert "".join(cell["source"]).strip() != ""
        assert cell["outputs"] == []
        assert cell["execution_count"] is None


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_unexpected_dated_series_outputs_remain(name):
    nb = _load(name)
    allowed = ALLOWED_DATED_OUTPUT_CELLS[name]
    dated_cells = set()
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        if any(DATE_RE.search(_output_text(out)) for out in cell.get("outputs", [])):
            dated_cells.add(idx)
    assert dated_cells <= allowed


def test_error_metric_tables_preserved():
    for name, cell_idx in (
        ("02_baselines.ipynb", 10),
        ("03_cnn.ipynb", 10),
        ("05_surface_cnn.ipynb", 10),
        ("06_surface_plots.ipynb", 3),
    ):
        cell = _load(name)["cells"][cell_idx]
        text = "\n".join(_output_text(out) for out in cell["outputs"])
        assert "mae" in text.lower()
