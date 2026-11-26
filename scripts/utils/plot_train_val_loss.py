from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


TRAIN_LOSS_CANDIDATES = (
    "train_loss",
    "loss_train",
    "training_loss",
    "train/loss",
    "train loss",
    "loss",
)
VAL_LOSS_CANDIDATES = (
    "val_loss",
    "valid_loss",
    "validation_loss",
    "loss_val",
    "val/loss",
    "validation loss",
)
X_CANDIDATES = ("epoch", "epochs", "step", "iter", "iteration")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot train and validation loss from CSV/TSV/JSON/XLSX table on one graph."
    )
    parser.add_argument("table", type=Path, help="Path to CSV, TSV, JSON, JSONL, or XLSX table")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output image path")
    parser.add_argument("--train-col", default="", help="Train loss column name")
    parser.add_argument("--val-col", default="", help="Validation loss column name")
    parser.add_argument("--x-col", default="", help="X-axis column name, for example epoch")
    parser.add_argument("--title", default="Train / Validation Loss")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--show", action="store_true", help="Open an interactive plot window")
    return parser.parse_args()


def normalize_name(value: str) -> str:
    return value.strip().lower().replace("_", " ").replace("-", " ")


def read_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_delimited(path, delimiter=",")
    if suffix in {".tsv", ".txt"}:
        return read_delimited(path, delimiter="\t")
    if suffix == ".json":
        return read_json(path)
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix in {".xlsx", ".xlsm"}:
        return read_xlsx(path)
    raise ValueError(f"Unsupported table format: {path.suffix}")


def read_delimited(path: Path, delimiter: str) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample) if sample.strip() else csv.excel
        if delimiter:
            dialect.delimiter = delimiter
        return list(csv.DictReader(f, dialect=dialect))


def read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("rows", "data", "history", "metrics"):
            value = data.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
    raise ValueError("JSON must be a list of objects or contain rows/data/history/metrics list")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            item = json.loads(line)
            if isinstance(item, dict):
                rows.append(item)
    return rows


def read_xlsx(path: Path) -> list[dict[str, Any]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("XLSX support requires openpyxl: pip install openpyxl") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    iterator = sheet.iter_rows(values_only=True)
    headers = [str(value).strip() if value is not None else "" for value in next(iterator)]
    rows = []
    for values in iterator:
        row = {header: value for header, value in zip(headers, values) if header}
        if any(value is not None and str(value).strip() != "" for value in row.values()):
            rows.append(row)
    return rows


def find_column(rows: list[dict[str, Any]], explicit: str, candidates: tuple[str, ...], label: str) -> str:
    if not rows:
        raise ValueError("Input table has no rows")
    columns = list(rows[0].keys())
    if explicit:
        if explicit in columns:
            return explicit
        raise ValueError(f"{label} column not found: {explicit}. Available columns: {columns}")

    normalized = {normalize_name(column): column for column in columns}
    for candidate in candidates:
        key = normalize_name(candidate)
        if key in normalized:
            return normalized[key]

    for column in columns:
        column_key = normalize_name(column)
        if all(part in column_key for part in normalize_name(label).split()):
            return column

    raise ValueError(f"Could not auto-detect {label} column. Available columns: {columns}")


def find_optional_x_column(rows: list[dict[str, Any]], explicit: str) -> str | None:
    if explicit:
        return find_column(rows, explicit, (), "x")

    columns = list(rows[0].keys())
    normalized = {normalize_name(column): column for column in columns}
    for candidate in X_CANDIDATES:
        key = normalize_name(candidate)
        if key in normalized:
            return normalized[key]
    return None


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def build_series(rows: list[dict[str, Any]], train_col: str, val_col: str, x_col: str | None):
    x_values: list[float] = []
    train_values: list[float] = []
    val_values: list[float] = []

    for index, row in enumerate(rows, start=1):
        train = as_float(row.get(train_col))
        val = as_float(row.get(val_col))
        if train is None or val is None:
            continue

        x = as_float(row.get(x_col)) if x_col else None
        x_values.append(x if x is not None else float(index))
        train_values.append(train)
        val_values.append(val)

    if not train_values:
        raise ValueError("No rows with numeric train/val loss values were found")
    return x_values, train_values, val_values


def default_output_path(table_path: Path) -> Path:
    return table_path.with_name(f"{table_path.stem}_train_val_loss.png")


def plot_losses(
    x_values: list[float],
    train_values: list[float],
    val_values: list[float],
    x_label: str,
    output: Path,
    title: str,
    dpi: int,
    show: bool,
) -> None:
    plt.figure(figsize=(9, 5.2))
    plt.plot(x_values, train_values, marker="o", markersize=3, linewidth=2, label="Train loss")
    plt.plot(x_values, val_values, marker="o", markersize=3, linewidth=2, label="Validation loss")
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=dpi)
    if show:
        plt.show()
    plt.close()


def main() -> None:
    args = parse_args()
    table_path = args.table.resolve()
    if not table_path.is_file():
        raise FileNotFoundError(f"Table not found: {table_path}")

    rows = read_rows(table_path)
    train_col = find_column(rows, args.train_col, TRAIN_LOSS_CANDIDATES, "train loss")
    val_col = find_column(rows, args.val_col, VAL_LOSS_CANDIDATES, "validation loss")
    x_col = find_optional_x_column(rows, args.x_col)

    x_values, train_values, val_values = build_series(rows, train_col, val_col, x_col)
    output = (args.output or default_output_path(table_path)).resolve()
    plot_losses(
        x_values=x_values,
        train_values=train_values,
        val_values=val_values,
        x_label=x_col or "row",
        output=output,
        title=args.title,
        dpi=args.dpi,
        show=args.show,
    )

    print(f"Rows plotted: {len(train_values)}")
    print(f"Train column: {train_col}")
    print(f"Validation column: {val_col}")
    print(f"X column: {x_col or 'row index'}")
    print(f"Saved plot: {output}")


if __name__ == "__main__":
    main()
