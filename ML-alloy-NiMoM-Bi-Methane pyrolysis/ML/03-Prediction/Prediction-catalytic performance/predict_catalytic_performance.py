"""Predict catalytic performance using the revised independent NNLS models."""

import argparse
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "02-ML"))
from independent_nnls import TARGETS, fit_independent, load_target, predict_independent

SHEETS = ("M3xMox_Bi", "Ni3xMoxMy_Bi_1", "Ni3xMoxMy_Bi_2")
OUTPUT_NAMES = {
    "CH4_Conversion": "Predicted CH4 conversion (%)",
    "H2_Yield": "Predicted H2 yield (%)",
}
RESULT_COLUMNS = [
    "Candidate ID", "Design family", "M element", "M atomic number",
    "x (mol%)", "y (mol%)", "Catalyst Name", "Catalyst-molar-percent",
    "Catalyst-mass-percent", "Temperature (deg C)", "CH4 Flow rate (mL/min)",
    "Pressure (MPa)", "CH4 Concentration (%)", "GHSV (h^-1)", "Catalyst Height (cm)",
]


def add_wide_composition(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    prepared = frame.copy()
    for name in features:
        if name.endswith("_wt") or name.startswith("AF_"):
            if name not in prepared:
                prepared[name] = 0.0
            else:
                prepared[name] = pd.to_numeric(prepared[name], errors="coerce").fillna(0.0)
    for element in ("Ni", "Mo", "Bi"):
        wt_name, af_name = f"{element}_wt", f"AF_{element}"
        if wt_name in prepared:
            prepared[wt_name] += pd.to_numeric(
                prepared[f"wt_{element} (%)"], errors="coerce"
            ).fillna(0.0)
        if af_name in prepared:
            prepared[af_name] += pd.to_numeric(
                prepared[f"n_{element} (mol%)"], errors="coerce"
            ).fillna(0.0).div(100.0)
    m_elements = prepared["M element"].astype(str)
    wt_m = pd.to_numeric(prepared["wt_M (%)"], errors="coerce").fillna(0.0)
    af_m = pd.to_numeric(prepared["n_M (mol%)"], errors="coerce").fillna(0.0).div(100.0)
    for element in sorted(m_elements.unique()):
        mask = m_elements.eq(element)
        if f"{element}_wt" in prepared:
            prepared.loc[mask, f"{element}_wt"] += wt_m.loc[mask]
        if f"AF_{element}" in prepared:
            prepared.loc[mask, f"AF_{element}"] += af_m.loc[mask]
    if "Element_wt_sum" in features:
        prepared["Element_wt_sum"] = sum(
            pd.to_numeric(prepared[f"wt_{element} (%)"], errors="coerce").fillna(0.0)
            for element in ("Ni", "Mo", "M", "Bi")
        )
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, choices=(800, 1200), default=800)
    parser.add_argument("--candidate-workbook", type=Path)
    parser.add_argument("--output-workbook", type=Path)
    args = parser.parse_args()

    work = HERE / "outputs"
    candidates = args.candidate_workbook or work / f"candidate-features-{args.temperature}C.xlsx"
    output = args.output_workbook or work / f"catalytic-performance-{args.temperature}C.xlsx"
    with pd.ExcelFile(candidates) as candidate_book:
        models = {}
        for target in TARGETS:
            x, y = load_target(target)
            models[target] = (x.columns.tolist(), fit_independent(target, x, y, seed=142))

        output.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            for sheet in SHEETS:
                frame = pd.read_excel(candidate_book, sheet_name=sheet)
                result = frame[RESULT_COLUMNS].copy()
                if not result["Temperature (deg C)"].eq(args.temperature).all():
                    raise ValueError(f"Candidate temperature does not match --temperature in {sheet}")
                for target, (features, model) in models.items():
                    prepared = add_wide_composition(frame, features)
                    matrix = prepared[features].apply(pd.to_numeric, errors="coerce")
                    result[OUTPUT_NAMES[target]] = predict_independent(model, matrix)
                result.to_excel(writer, sheet_name=sheet, index=False)
    print(output)


if __name__ == "__main__":
    main()
