# Turbofan Engine Remaining Useful Life (RUL) Predictor

Predictive maintenance pipeline on the **NASA C-MAPSS FD001** dataset to estimate engine Remaining Useful Life (RUL) and evaluate a leak-free threshold-based maintenance scheduling policy.

## Problem

Unplanned aircraft engine failures are costly and hazardous, while overly conservative fixed-schedule maintenance wastes useful component life. The objective is to predict how many operational cycles remain before failure (**Remaining Useful Life, RUL**) from multivariate engine sensor time series so planned maintenance can be triggered safely before failure occurs.

## Data

- **Dataset:** NASA C-MAPSS (`FD001` subset) — `100` run-to-failure training engines (`20,631` rows) and `100` truncated test engines (`13,096` rows, with true RUL at the last observed cycle provided in `data/RUL_FD001.txt`).
- **Sensor selection:** Of the 21 raw sensors (`s1`–`s21`), **14 informative sensors** (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`) with standard deviation `> 0.01` on the training set are retained. The remaining **7 sensors** (`s1, s5, s6, s10, s16, s18, s19`) are constant or near-constant under FD001's single operating condition and are dropped.
- **Citation:** A. Saxena and K. Goebel, 2008, *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository.

## Method

- **Target formulation:** Training RUL is computed per engine (`max_cycle - cycle`) and **clipped at 125 cycles** (piecewise linear degradation assumption: engines behave nominally early in life before observable wear begins).
- **Leak-free scaling:** `MinMaxScaler` is fit **strictly on the training sensors** and applied to both train and test sets.
- **Temporal feature engineering:** Causal per-engine rolling mean (`_m5`, `_m10`, `_m20`), rolling standard deviation (`_sd5`, `_sd10`, `_sd20`) over windows of `5`, `10`, and `20` cycles, plus 10-cycle sensor differences (`_diff10`) are computed for all 14 kept sensors, yielding **112 total features** (`14` scaled sensors + `42` rolling means + `42` rolling stds + `14` `diff10` trend features). Expanding from the initial `(5, 10)` window set (`70` features) to `112` features reduced test RMSE across all three models.
- **Leak-free cross-validation:** Models (`Ridge`, `RandomForestRegressor`, `LGBMRegressor`) are evaluated with **5-fold `GroupKFold`** grouped by engine `unit` so cycles from the same engine never appear in both train and validation folds.
- **Official test evaluation:** Each model is refit on all training data and evaluated on the **final observed cycle** of each of the 100 test engines using RMSE, MAE, and the asymmetric NASA score (which penalizes late over-predictions more heavily than early under-predictions).

## Results

### Cross-Validation & Test Performance

| Model | 5-Fold GroupKFold CV RMSE (all cycles) | Test RMSE (last cycle) | Test MAE (last cycle) | Test NASA Score (last cycle) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge** (baseline) | `18.30 ± 0.57` | **`18.61`** | `14.97` | **`595.56`** |
| **RandomForest** | `17.95 ± 1.44` | `19.89` | `14.09` | `1324.75` |
| **LightGBM** | **`16.93 ± 1.24`** | `18.67` | **`13.38`** | `988.05` |

- **Feature expansion impact vs. initial 70-feature baseline:** Adding the 20-cycle window and `diff10` features reduced test RMSE for Ridge (`21.38 → 18.61`, `-12.96%`), RandomForest (`20.01 → 19.89`, `-0.60%`), and LightGBM (`19.79 → 18.67`, `-5.66%`).
- **CV vs. Test note:** CV RMSE is computed across all engine cycles, whereas test RMSE is evaluated on the last observed cycle of each test engine only, so they are not directly comparable.
- **Model trade-offs:** LightGBM achieves the best CV RMSE (`16.93`) and test MAE (`13.38`), while Ridge edges out LightGBM slightly on last-cycle test RMSE (`18.61` vs `18.67`) and achieves a substantially lower NASA score (`595.56` vs `988.05`), because the asymmetric NASA score heavily penalizes late (over-predicted) RUL errors.

## Plots & Explainability

### Predicted vs Actual RUL (Best Test RMSE Model: Ridge)

![Predicted vs Actual RUL](plots/pred_vs_true.png)

### SHAP Summary (LightGBM)

![SHAP Summary Plot](plots/shap_summary.png)

Top features by mean `|SHAP|` on the 100 test endpoints are `s4_m10` (`6.42`), `s11_m5` (`4.16`), `s4_m5` (`4.04`), `s15_m5` (`3.02`), `s15_m10` (`2.97`), and `s14_m20` (`2.85`). Visual inspection of `plots/shap_summary.png` confirms that high values of **`s4`**, **`s9`**, **`s11`**, and **`s15`** consistently push predicted RUL downward (SHAP captures model association, not physical causation):

- **`s4` (LPT outlet total temperature, T50):** High rolling values push predicted RUL lower, which is associated with elevated turbine outlet temperatures observed late in engine life.
- **`s9` (Physical core speed, Nc) / `s11` (HPC outlet static pressure, Ps30):** High rolling values push predicted RUL lower, which is associated with higher core speeds and compressor outlet static pressures near end-of-life.
- **`s15` (Bypass ratio, BPR):** High rolling values push predicted RUL lower, which is associated with higher bypass ratio readings observed late in the cycle trajectory.

<details>
<summary>Exploratory plots: sensor correlation with RUL and sample trajectory (s2)</summary>

![Correlation with RUL](plots/corr_with_rul.png)

![Sample Sensor Trajectory s2](plots/sensor_s2.png)

</details>

## Simulated Cost Analysis

To translate LightGBM RUL predictions into an illustrative scheduling policy without threshold leakage, the safety buffer threshold `T*` is selected strictly from 5-fold `GroupKFold` out-of-fold (OOF) predictions against unclipped training RUL (sweeping `T` from `0` to `80` in steps of `5`), then evaluated **once** on the held-out test set. Maintenance is triggered `max(pred - T*, 0)` cycles from the current cycle.

- **Assumed cost parameters:** unplanned failure = `10`, planned maintenance = `1`, wasted useful life = `0.02` per remaining cycle, compared against a run-to-failure baseline (`10.0` per engine).
- **Result (LightGBM):** Under these assumptions, CV selects **`T* = 45` cycles**. Evaluated once on the test set with `LightGBM`, this policy yields an average simulated cost of **`1.987` per engine**, a **`3%` failure rate**, and an **`80%` simulated cost reduction** versus run-to-failure.
- **Ridge vs. LightGBM cost comparison:** Applying the exact same CV-selected threshold procedure to `Ridge` selects `T* = 40` and gives a lower test simulated cost of **`1.674` per engine** with a **`0%` failure rate** (`83%` saving vs. run-to-failure). Ridge outperforms LightGBM on simulated cost for the same reason it achieves a better NASA score (`595.56` vs. `988.05`): it produces fewer severe late (over-predicted) RUL errors, which are what cause unexpected failures.
- *Disclaimer:* This is strictly a **simulated cost** driven entirely by the chosen placeholder cost weights and should not be interpreted as a real-world financial figure.

![Simulated Maintenance Cost vs Threshold T](plots/cost_vs_threshold.png)

## Limitations

- **Simulated dataset:** C-MAPSS trajectories come from a thermodynamic simulator rather than field telemetry from real fleet operations.
- **Single operating condition:** `FD001` covers only one operating regime (sea-level static) and a single fault mode (HPC degradation); multi-condition datasets (`FD002`–`FD004`) require condition-aware normalization and modeling.
- **Made-up cost assumptions:** The maintenance cost weights (`10 / 1 / 0.02`) are illustrative assumptions chosen to demonstrate threshold selection, not empirical airline maintenance costs.
- **CV vs. test snapshot mismatch & noisy failure rate:** The CV snapshots used to pick `T*` span whole engine lifetimes, while the test set uses last-cycle snapshots, so `T*` is approximate. In addition, the `3%` failure rate represents only `3` of `100` engines, so it is noisy.
- **Moderate absolute RMSE:** An absolute RMSE of about `18.6` is moderate for `FD001`, and sequence models (such as LSTM or 1D CNN) typically do better.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook notebooks/rul_predictor.ipynb
   ```
3. Run all cells sequentially to reproduce `results.csv` and all figures in `plots/`.
