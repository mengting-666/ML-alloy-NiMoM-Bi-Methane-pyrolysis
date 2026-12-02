# Data preparation

The public literature tables are in [Data-collection](../../Data-collection). The model scripts start from the prepared inputs in [ML](..).

1. Standardize missing values and parse unambiguous numeric records.
2. Retain reported CH₄ conversion and H₂ yield as separate percentage outcomes. Exclude explicitly extrapolated targets and correct confirmed differences in yield definitions.
3. Convert reported element weight fractions to atomic fractions. Generate 171 composition descriptors using Matminer and combine them with the operating variables.
4. Use the independent-model subsets for the two NestedNNLSBlend models. These use the predictor lists in [independent-features.json](../02-ML/independent-features.json).
5. For the coupled model, use the eligible pure-methane and methane/inert records and the available same-condition selectivity labels. Keep matched experimental conditions in the same fold.

The prepared inputs include the effects of the original record-level decisions. The public literature tables omit the identifiers and evidence fields used for those decisions.
