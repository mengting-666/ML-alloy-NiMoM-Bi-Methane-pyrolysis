# Machine learning for molten-alloy methane pyrolysis

This repository accompanies the article **“Data–driven discovery for hydrogen production via methane pyrolysis using large language models,”** published in the *Journal of Energy Chemistry*. The study uses large language models to extract catalyst data from the literature, followed by researcher verification and machine learning to guide the design of molten-alloy catalysts for hydrogen production.

The repository provides public datasets for molten-alloy and supported catalysts, prepared Matminer features, and Python scripts for model training and candidate screening. Independent NestedNNLSBlend models predict methane conversion and hydrogen yield across 100,824 candidate alloy compositions. MAPP melting-point estimates are used to screen candidates for operation at 800 °C. The package also includes the stoichiometrically coupled NNLS model used in the revised study.

## Data

- [Molten-alloy literature data](Data-collection/01_MP_molten_alloy_catalysts.xlsx) and [supported-catalyst literature data](Data-collection/02_MP_supported_catalysts.xlsx) are the public literature tables.
- [Prepared feature tables](ML/training-data.xlsx) contain 2,073 CH₄ conversion records and 899 H₂ yield records.
- [Independent-model training tables](ML/model-training-data.xlsx) contain the 1,967 CH₄ conversion and 872 H₂ yield records used for the independent-target comparison and candidate screening models.
- [Coupled-model inputs](ML/02-ML/coupled-training.json.gz) contain 1,946 conversion records, 844 yield records, and 659 paired selectivity labels from the final training run. These are the eligible records used to compute the coupled model's held-out metrics. The broader prepared tables contain 2,073 and 899 records, respectively. The manuscript reports the broader counts alongside the coupled metrics. The archived coupled fit used the smaller eligible subsets after the cofeed and label checks. The compressed input stores the synchronized fold assignments and anonymous experimental-condition groups.
- See [data preparation](ML/01-data-cleaning/README.md) for the steps used to obtain the model inputs.

## Setup

The revision used Python 3.13.9. Install the dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Models

Activation energy is excluded from the predictor lists. The independent models use median imputation with missingness indicators and learn normalized nonnegative least-squares weights from three shuffled inner folds. Both models are refit on their full training subsets for candidate prediction.

```sh
python ML/02-ML/evaluate_independent_nnls.py
python ML/02-ML/evaluate_coupled_nnls.py
```

The independent entry point defaults to shuffled ten-fold cross-validation with seed 42. Use `--seeds 42 142 742 842 942` for the additional random splits. The coupled entry point uses the saved synchronized outer folds. Its inner training fits bounded conversion and hydrogen-selectivity heads, uses partial H₂ labels for auxiliary training, and computes H₂ yield as conversion × selectivity / 100. Add `--full-fit` to also save the fitted coupled model.

The source-grouped analysis requires literature identifiers omitted from the public tables. The earlier comparison results in `ML/02-ML/` document prior model configurations.

## Candidate screening

The candidate builder enumerates 100,824 compositions across the two alloy families and generates 171 Matminer descriptors. The reference conditions are 800 °C, 4 mL/min methane, 0.206 MPa, 100% methane feed, 1 cm catalyst height, and 477.48 h⁻¹ GHSV. The candidate model adapter retains the elemental encoding of the original independent screening run.

```sh
python "ML/03-Prediction/Prediction-catalytic performance/build_candidate_features.py"
python "ML/03-Prediction/Prediction-catalytic performance/predict_catalytic_performance.py"
python "ML/03-Prediction/Prediction-melting point/screen_candidates.py"
```

The screen joins predictions by candidate ID to the supplied MAPP results, applies the study's element eligibility list, and keeps candidates with Tₘ + reported standard error ≤ 1073.15 K. The balanced score is the smaller of the conversion and yield percentiles calculated across the full grid. Use `--temperature 1200` with all three commands for the 1,200 °C grid and its corresponding cutoff. Generated files are written to `outputs/` directories. The original catalytic prediction workbook records the earlier model and conditions.

To request new melting-point estimates, run `predict_melting_point.py` in the melting-point folder. The script sends candidate molar formulas to the external MAPP service. Pass the resulting workbook with `screen_candidates.py --melting <workbook>` to use those estimates in screening.

Hong, Q.-J., Ushakov, S. V., van de Walle, A., and Navrotsky, A. (2022). Melting temperature prediction using a graph neural network model: From ancient minerals to new materials. *Proceedings of the National Academy of Sciences*, 119(36), e2209630119. [DOI](https://doi.org/10.1073/pnas.2209630119).

## Author contact

For questions about the data or code, contact [1906593216@qq.com](mailto:1906593216@qq.com).
