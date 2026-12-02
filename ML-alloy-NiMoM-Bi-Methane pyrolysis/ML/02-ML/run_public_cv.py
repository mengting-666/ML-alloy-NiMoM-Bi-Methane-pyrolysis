"""Run a reproducible baseline on the public Matminer training workbook.

This baseline uses random folds. Its scores are not comparable to the archived
grouped-validation scores, which used metadata omitted from the public data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT.parent / "training-data.xlsx"
DATASETS = (
    ("CH4 conversion", "Matminer_CH4_Conversion"),
    ("H2 yield", "Matminer_H2_Yield"),
)
EXCLUDE = {
    "Dataset",
    "Target name",
    "Target value",
    "Catalyst Name",
    "Catalyst-molar-percent",
    "Catalyst-mass-percent",
    "Atomic formula",
}


def evaluate(label: str, sheet: str) -> list[dict[str, object]]:
    frame = pd.read_excel(WORKBOOK, sheet_name=sheet)
    y = pd.to_numeric(frame["Target value"], errors="coerce")
    columns = [name for name in frame if name not in EXCLUDE]
    features = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = y.notna()
    x, y = features.loc[valid], y.loc[valid]
    x = x.loc[:, (x.notna().mean(axis=0) >= 0.10) & (x.nunique(dropna=True) > 1)]
    if len(x) < 10 or x.shape[1] == 0:
        raise ValueError(f"Insufficient numeric data in {WORKBOOK}/{sheet}")

    rows = []
    cv = KFold(n_splits=10, shuffle=True, random_state=42)
    for fold, (train, test) in enumerate(cv.split(x), start=1):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
        model.fit(x.iloc[train], y.iloc[train])
        prediction = np.clip(model.predict(x.iloc[test]), 0, 100)
        actual = y.iloc[test]
        rows.append({
            "target": label,
            "fold": fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "features": x.shape[1],
            "r2": r2_score(actual, prediction),
            "rmse": np.sqrt(mean_squared_error(actual, prediction)),
            "mae": mean_absolute_error(actual, prediction),
        })
    return rows


def main() -> None:
    rows = [row for label, sheet in DATASETS for row in evaluate(label, sheet)]
    output = ROOT / "outputs" / "ridge-baseline.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for label in {row["target"] for row in rows}:
        subset = [row for row in rows if row["target"] == label]
        print(f"{label}: {len(subset)} folds, mean MAE={np.mean([row['mae'] for row in subset]):.3f}")
    print(output)


if __name__ == "__main__":
    main()
