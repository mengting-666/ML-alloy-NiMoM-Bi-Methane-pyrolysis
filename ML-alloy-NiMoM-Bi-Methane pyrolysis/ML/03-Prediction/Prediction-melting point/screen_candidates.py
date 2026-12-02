"""Rank candidates that pass the manuscript's element and melting-point criteria."""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SHEETS = ("M3xMox_Bi", "Ni3xMoxMy_Bi_1", "Ni3xMoxMy_Bi_2")
CH4 = "Predicted CH4 conversion (%)"
H2 = "Predicted H2 yield (%)"
MELTING = ["Candidate ID", "Melting Point (K)", "Standard error (K)"]
RADIOACTIVE = {
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",
    "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl",
    "Mc", "Lv", "Ts", "Og",
}
HIGH_CONCERN = {"Be", "Cd", "Hg", "Tl", "Pb", "As"}



def read_candidates(path, columns=None):
    with pd.ExcelFile(path) as work:
        return pd.concat(
            [pd.read_excel(work, sheet_name=sheet, usecols=columns) for sheet in SHEETS],
            ignore_index=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=int, choices=(800, 1200), default=800)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--melting", type=Path, default=HERE / "01-melting-point-predictions.xlsx")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    work = HERE.parent / "Prediction-catalytic performance" / "outputs"
    predictions = args.predictions or work / f"catalytic-performance-{args.temperature}C.xlsx"
    output = args.output or work / f"eligible-candidates-{args.temperature}C.csv"
    frame = read_candidates(predictions)
    if not frame["Temperature (deg C)"].eq(args.temperature).all():
        raise ValueError("Prediction temperature does not match --temperature")
    if len(frame) != 100824 or not frame["Candidate ID"].is_unique:
        raise ValueError("Expected 100,824 unique candidate rows for full-grid percentiles")
    if frame[[CH4, H2]].isna().any().any():
        raise ValueError("Candidate performance predictions are incomplete")
    frame["CH4 percentile"] = frame[CH4].rank(method="average", pct=True)
    frame["H2 percentile"] = frame[H2].rank(method="average", pct=True)
    percentiles = frame[["CH4 percentile", "H2 percentile"]]
    frame["Balanced score"] = percentiles.min(axis=1)
    frame["Mean percentile"] = percentiles.mean(axis=1)

    frame = frame.merge(read_candidates(args.melting, MELTING), on="Candidate ID",
                        how="left", validate="one_to_one")
    if frame[MELTING[1:]].isna().any().any():
        raise ValueError("Missing melting temperatures or standard errors for screened candidates")
    cutoff = args.temperature + 273.15
    frame["Thermal margin (K)"] = cutoff - frame["Melting Point (K)"] - frame["Standard error (K)"]
    eligible = frame.loc[
        ~frame["M element"].isin(RADIOACTIVE | HIGH_CONCERN) & frame["Thermal margin (K)"].ge(0)
    ].sort_values(
        ["Balanced score", "Mean percentile", CH4, H2, "Candidate ID"],
        ascending=[False, False, False, False, True], kind="stable",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    eligible.to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
