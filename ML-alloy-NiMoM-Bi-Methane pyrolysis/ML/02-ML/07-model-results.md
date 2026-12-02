# Matminer机器学习结果

> 历史研究结果。公开版移除了文献分组字段，按文献分组的指标不能仅用公开数据精确重算。

## 1. 数据与特征

| Target | Rows | Input columns | Numeric candidates | Redundant numeric columns removed | Final features |
|---|---|---|---|---|---|
| CH4_Conversion | 1967 | 263 | 215 | 23 | 192 |
| H2_Yield | 872 | 263 | 188 | 34 | 154 |

## 2. CH4_Conversion

### 随机10折前5名

| Rank | Model | OOF R2 | OOF RMSE | OOF MAE |
|---|---|---|---|---|
| 1 | HistGradientBoosting | 0.9470 | 5.0549 | 2.0675 |
| 2 | GradientBoosting | 0.9366 | 5.5289 | 3.1264 |
| 3 | KNN_k15 | 0.9194 | 6.2350 | 2.5664 |
| 4 | ExtraTrees | 0.9091 | 6.6210 | 3.1479 |
| 5 | RandomForest | 0.9089 | 6.6269 | 3.2557 |

### 文献分组五折验证前5名

| Rank | Model | OOF R2 | OOF RMSE | OOF MAE |
|---|---|---|---|---|
| 1 | HistGradientBoosting | 0.2001 | 19.6418 | 15.9527 |
| 2 | GradientBoosting | 0.0577 | 21.3177 | 17.1443 |
| 3 | ElasticNet | -0.0857 | 22.8829 | 17.6703 |
| 4 | RandomForest | -0.1021 | 23.0550 | 19.3263 |
| 5 | SVR_RBF | -0.1329 | 23.3750 | 19.4244 |

### 随机10折最优模型 HistGradientBoosting 的前12项permutation importance

| Rank | Feature | Normalized importance mean | Normalized importance SD | RMSE increase mean |
|---|---|---|---|---|
| 1 | Temperature (deg C) | 0.4674 | 0.0387 | 18.8928 |
| 2 | CH4 Flow rate (mL/min) | 0.0699 | 0.0178 | 2.8599 |
| 3 | MM_Magpie_MagpieData mean SpaceGroupNumber | 0.0698 | 0.0396 | 2.9313 |
| 4 | GHSV (h^-1) | 0.0578 | 0.0205 | 2.3389 |
| 5 | Catalyst Bed Volume (mL) | 0.0555 | 0.0141 | 2.2609 |
| 6 | MM_Magpie_MagpieData range NpUnfilled | 0.0371 | 0.0149 | 1.4911 |
| 7 | Catalyst Height (cm) | 0.0338 | 0.0107 | 1.3806 |
| 8 | Reaction Time (h) | 0.0335 | 0.0068 | 1.3632 |
| 9 | MM_Magpie_MagpieData mean NpValence | 0.0289 | 0.0200 | 1.1467 |
| 10 | MM_Magpie_MagpieData mean Electronegativity | 0.0205 | 0.0133 | 0.8530 |
| 11 | CH4 Concentration (%) | 0.0203 | 0.0095 | 0.8383 |
| 12 | MM_Wen_Interant p electrons | 0.0153 | 0.0469 | 0.5417 |

## 3. H2_Yield

### 随机10折前5名

| Rank | Model | OOF R2 | OOF RMSE | OOF MAE |
|---|---|---|---|---|
| 1 | GradientBoosting | 0.9631 | 4.0797 | 1.7974 |
| 2 | HistGradientBoosting | 0.9517 | 4.6720 | 1.5348 |
| 3 | Lasso | 0.9322 | 5.5336 | 3.0894 |
| 4 | ElasticNet | 0.9263 | 5.7676 | 3.2899 |
| 5 | KNN_k15 | 0.9255 | 5.8001 | 2.0182 |

### 文献分组五折验证前5名

| Rank | Model | OOF R2 | OOF RMSE | OOF MAE |
|---|---|---|---|---|
| 1 | KNN_k15 | -0.2713 | 23.9569 | 20.9342 |
| 2 | ExtraTrees | -0.4558 | 25.6369 | 23.0957 |
| 3 | RandomForest | -0.7460 | 28.0760 | 25.6162 |
| 4 | DummyMean | -1.0889 | 30.7091 | 28.6118 |
| 5 | ElasticNet | -1.1143 | 30.8949 | 26.0576 |

### 随机10折最优模型 GradientBoosting 的前12项permutation importance

| Rank | Feature | Normalized importance mean | Normalized importance SD | RMSE increase mean |
|---|---|---|---|---|
| 1 | Temperature (deg C) | 0.4969 | 0.0603 | 16.9533 |
| 2 | CH4 Flow rate (mL/min) | 0.1159 | 0.0192 | 4.0457 |
| 3 | Catalyst Height (cm) | 0.1020 | 0.0331 | 3.5809 |
| 4 | MM_Magpie_MagpieData mean Electronegativity | 0.0500 | 0.0124 | 1.7451 |
| 5 | MM_Magpie_MagpieData avg_dev CovalentRadius | 0.0347 | 0.0241 | 1.1742 |
| 6 | Reactor Inner Diameter (cm) | 0.0317 | 0.0152 | 1.1238 |
| 7 | MM_Wen_Electronegativity delta | 0.0312 | 0.0230 | 1.0852 |
| 8 | MM_Magpie_MagpieData mean NpValence | 0.0233 | 0.0111 | 0.8495 |
| 9 | MM_Magpie_MagpieData mean NUnfilled | 0.0222 | 0.0181 | 0.8514 |
| 10 | GHSV (h^-1) | 0.0218 | 0.0088 | 0.7780 |
| 11 | Catalyst Bed Volume (mL) | 0.0128 | 0.0110 | 0.4451 |
| 12 | Pressure (MPa) | 0.0122 | 0.0094 | 0.4627 |

## 4. OOF指标说明

OOF是**Out-of-Fold prediction（折外预测）**。以随机10折交叉验证为例：

1. 将全部数据随机分为10折。
2. 每次使用其中9折训练模型，仅预测未参加本次训练的剩余1折。
3. 重复10次，使每条数据都获得一次来自“未使用该条数据训练的模型”的预测值。
4. 将全部测试折预测按原始行顺序合并，得到完整的OOF predictions。

本报告中的指标含义如下：

- **OOF R²**：使用所有折外预测与真实值计算的决定系数。
- **OOF RMSE**：所有折外预测的均方根误差，单位为目标变量的百分点（%）。
- **OOF MAE**：所有折外预测的平均绝对误差，单位为百分点（%）。

OOF指标比直接在完整训练集上计算的拟合指标更能反映模型对未参与相应训练的数据的预测能力。但是，本项目的随机10折可能将同一文献来源或相同/近似催化剂组成分入训练折和测试折，因此随机10折OOF主要表示当前数据分布内的内部预测能力。跨文献来源泛化应重点参考按文献分组字段划分的GroupKFold OOF结果。

## 5. 解释边界

- Matminer描述符由催化剂组成确定；同一组成在多行工艺条件中重复，因此随机10折可能同时在训练与测试中看到相同或近似组成。
- 文献分组五折验证更严格地测试跨文献来源泛化；若其结果显著低于随机10折，应以GroupKFold作为外推能力的主要警示。
- permutation importance反映当前模型和当前数据分布中的预测贡献，不等同于因果机制。
- 完整特征排除原因见`03-feature-list.csv`，包括常数、高缺失和近完全线性冗余列。
- H₂的文献分组五折验证中Lasso出现一次收敛警告；Lasso并非该验证下的最优模型，其结果保留用于完整审计。
