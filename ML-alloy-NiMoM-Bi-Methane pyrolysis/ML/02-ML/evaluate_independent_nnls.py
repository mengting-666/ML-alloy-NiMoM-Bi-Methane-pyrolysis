"""Evaluate the two independent-target ensembles on shuffled outer folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from independent_nnls import HERE, TARGETS, fit_independent, load_target, predict_independent, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42],
                        help="Seed 42 reproduces the original Random10 protocol")
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "independent-cv.csv")
    args = parser.parse_args()

    rows = []
    for target in TARGETS:
        x, y = load_target(target)
        for seed in args.seeds:
            oof = np.empty(len(y))
            for fold, (train, test) in enumerate(KFold(10, shuffle=True, random_state=seed).split(x), 1):
                model = fit_independent(target, x.iloc[train], y.iloc[train], seed + fold)
                oof[test] = predict_independent(model, x.iloc[test])
            rows.append({"Target": target, "Seed": seed, **scores(y, oof)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
