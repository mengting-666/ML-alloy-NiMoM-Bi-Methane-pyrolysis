"""Run the synchronized outer folds for the coupled NNLS model."""

import argparse
import gzip
import json
from pathlib import Path

import joblib
import pandas as pd

from coupled_nnls import fit_joint_model
from independent_nnls import scores

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "outputs" / "coupled")
    parser.add_argument("--full-fit", action="store_true", help="Also save a model fitted on all eligible records")
    args = parser.parse_args()
    with gzip.open(HERE / "coupled-training.json.gz", "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    predictors = data["conversion_features"], data["selectivity_features"]
    tables = {key: pd.DataFrame(**value) for key, value in data["tables"].items()}
    conversion, hydrogen, selectivity = (tables[key] for key in ("conversion", "yield", "selectivity"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    predictions = []
    for fold in range(1, 11):
        training = [table.loc[table["Fold"].ne(fold)] for table in (conversion, hydrogen, selectivity)]
        model = fit_joint_model(*training, *predictors, seed=42 + fold)
        for target, frame, head in (("CH4_Conversion", conversion, 0), ("H2_Yield", hydrogen, 1)):
            test = frame.loc[frame["Fold"].eq(fold)]
            predictions.append(pd.DataFrame({
                "Target": target, "Fold": fold, "Observed": test["Target value"].to_numpy(),
                "Predicted": model.predict(test)[:, head],
            }))

    held_out = pd.concat(predictions, ignore_index=True)
    held_out.to_csv(args.output_dir / "held-out-predictions.csv", index=False)
    metrics = [{"Target": name, **scores(part["Observed"], part["Predicted"])}
               for name, part in held_out.groupby("Target", sort=False)]
    pd.DataFrame(metrics).to_csv(args.output_dir / "metrics.csv", index=False)

    if args.full_fit:
        model = fit_joint_model(conversion, hydrogen, selectivity, *predictors, seed=42)
        joblib.dump(model, args.output_dir / "coupled-nnls.joblib", compress=3)


if __name__ == "__main__":
    main()
