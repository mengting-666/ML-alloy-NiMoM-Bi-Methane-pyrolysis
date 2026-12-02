"""Query MAPP for melting temperatures of candidate compositions."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CANDIDATES = HERE.parent / "Prediction-catalytic performance" / "01-optimal-model-predictions.xlsx"
SHEETS = ("M3xMox_Bi", "Ni3xMoxMy_Bi_1", "Ni3xMoxMy_Bi_2")
MAPP_ENDPOINT = "http://206.207.50.58:5007/MT_ML_Qijun_Hong_Predict_noNN"
AMOUNT = re.compile(r"([A-Z][a-z]?)_(\d+(?:\.\d+)?)")


def mapp_formula(composition):
    tokens = AMOUNT.findall(composition)
    if not tokens:
        raise ValueError(f"Cannot parse candidate composition: {composition}")
    return "".join(f"{element}_{float(amount):g}" for element, amount in tokens)


def query_mapp(session, endpoint, formulas):
    response = session.post(endpoint, json=[{"9": formula} for formula in formulas], timeout=120)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or len(rows) != len(formulas):
        raise ValueError("MAPP returned a different number of rows than requested")
    values = [(float(row["melting temperature"]), float(row["standard error"])) for row in rows]
    if not np.isfinite(values).all():
        raise ValueError("MAPP returned a nonfinite melting temperature or standard error")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-workbook", type=Path, default=CANDIDATES)
    parser.add_argument("--output-workbook", type=Path, default=HERE / "outputs" / "melting-predictions.xlsx")
    parser.add_argument("--endpoint", default=MAPP_ENDPOINT)
    parser.add_argument("--chunk-size", type=int, default=500)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")

    predictions = {}
    with requests.Session() as session, pd.ExcelFile(args.candidate_workbook) as workbook:
        for sheet in SHEETS:
            result = pd.read_excel(workbook, sheet_name=sheet, usecols=["Candidate ID", "Catalyst-molar-percent"])
            formulas = result["Catalyst-molar-percent"].map(mapp_formula).tolist()
            values = []
            for start in range(0, len(formulas), args.chunk_size):
                values.extend(query_mapp(session, args.endpoint, formulas[start:start + args.chunk_size]))
            result["Formula for API"] = formulas
            result[["Melting Point (K)", "Standard error (K)"]] = pd.DataFrame(values, index=result.index)
            predictions[sheet] = result

    args.output_workbook.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output_workbook, engine="xlsxwriter") as writer:
        for sheet, result in predictions.items():
            result.to_excel(writer, sheet_name=sheet, index=False)
    print(args.output_workbook)


if __name__ == "__main__":
    main()
