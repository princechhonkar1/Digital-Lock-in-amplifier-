"""Saving experiment outputs to results/tables and results/figures."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"


def save_table(name: str, rows: list[dict], config: dict) -> Path:
    """Write rows to CSV and the configuration to a JSON file beside it."""
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (TABLES / f"{name}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def save_figure(name: str, figure) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    figure.savefig(path, dpi=200)
    return path
