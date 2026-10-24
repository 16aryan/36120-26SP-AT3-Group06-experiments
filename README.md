# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## Student A: Asset Performance Analytics

---

## 👥 Group 06 Team Profile & Task Allocation
- **Group:** Group 06 (UTS 36120 Spring 2026)
- **Student A:** Aryan Goel (ID: `26040826`) – Asset Performance Analytics (Target: API, XGBoost Regressor)
- **Student B:** Dhruv Sharma (ID: `25974991`) – Market Risk Analytics (Target: MRI, LightGBM Regressor) – branch `Student_B_25974991`, notebook `notebooks/36120_26SP_AT3_Group06_StudentB_25974991_experiment.ipynb`
- **Student C:** Trend Detection Analytics (Target: TC, XGBoost Classifier) – Deployed API: `https://three6120-26sp-at3-group06-studentc.onrender.com`
- **Student D:** Kang Fu (ID: `24998534`) – Trading Opportunity Analytics (Target: TOR, LightGBM Classifier) – Deployed API: `https://three6120-26sp-at3-group06-studentd.onrender.com`


### 👤 Student A Profile
- **Student Name:** Aryan Goel
- **Student ID:** 26040826
- **Assigned Role:** Student A – Asset Performance Analytics
- **Assigned Target:** Asset Performance Index (API)
- **Task Type:** Numerical Regression (Score range: 0.0 – 100.0)
- **Primary Algorithm:** XGBoost Regressor (`xgboost==3.3.0`)
- **Forecast Horizon:** +7 Days ($t+7$)
- **Optimization Strategy:** Optuna (`optuna==4.9.0`) with 5-Fold `TimeSeriesSplit` Cross-Validation
- **Deployment Platform:** Render Cloud Native Web Service (Python 3.12.13)
- **Live Production API:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
- **Interactive Swagger UI (API Docs):** [https://three6120-26sp-at3-group06-studenta.onrender.com/docs](https://three6120-26sp-at3-group06-studenta.onrender.com/docs)
- **Health Check Endpoint:** [https://three6120-26sp-at3-group06-studenta.onrender.com/health](https://three6120-26sp-at3-group06-studenta.onrender.com/health)

---

## 🎯 Task Objectives & Problem Formulation
The goal of Student A within the distributed cryptocurrency financial intelligence platform is to accurately forecast the **Asset Performance Index (API)** of cryptocurrencies 7 days into the future ($t+7$).

Forecasting 7 days ahead eliminates data leakage and ensures the model solves a genuine predictive problem rather than memorizing contemporaneous market conditions.

---

## 📐 Mathematical Formulation

### 1. Features Owned by Student A (Exposed via `/features`)
Calculated using historical daily observations up to time $t$:
- **Daily Return:**
  $$\text{DailyReturn}_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}}$$
- **5-Day Return:**
  $$\text{Return5}_t = \frac{\text{Close}_t - \text{Close}_{t-5}}{\text{Close}_{t-5}}$$
- **20-Day Return:**
  $$\text{Return20}_t = \frac{\text{Close}_t - \text{Close}_{t-20}}{\text{Close}_{t-20}}$$
- **Momentum Indicator:**
  $$\text{Momentum}_t = \text{Close}_t - \text{Close}_{t-20}$$

### 2. Model Input Features (Cross-Service Integration)
Student A's XGBoost model consumes 4 specific features:
1. `Return20` (Student A)
2. `TrendStrength` (Student B): $(\text{MA5} / \text{MA20}) - 1$
3. `RelativeVolume` (Student D): $\text{Volume}_t / \text{SMA20}(\text{Volume})$
4. `Volatility20` (Student C): 20-day rolling standard deviation of `DailyReturn`

### 3. Target Construction (Asset Performance Index at $t+7$)
The Asset Performance Index evaluates momentum, trend alignment, market participation, and price stability:
- **Return Strength (RS):**
  $$\text{RS} = \min\left(\max\left(\frac{\text{Return20} + 0.20}{0.40}, 0\right), 1\right)$$
- **Trend Strength Score (TS):**
  $$\text{TS} = \min\left(\max\left(\frac{\text{TrendStrength} + 0.10}{0.20}, 0\right), 1\right)$$
- **Relative Volume Score (RV):**
  $$\text{RV} = \frac{\min(\text{RelativeVolume}, 2)}{2}$$
- **Price Stability (PS):**
  $$\text{PS} = 1 - \text{Volatility20}$$
- **Asset Performance Index (API):**
  $$\text{API} = 100 \times (0.40 \cdot \text{RS} + 0.30 \cdot \text{TS} + 0.20 \cdot \text{RV} + 0.10 \cdot \text{PS})$$
- **Target Variable ($y$):**
  $$\text{Target}_t = \text{API}_{t+7}$$
*(Rows at time $t$ predict API at time $t+7$. The last 7 records without future ground truth are excluded from training).*

---

## 📊 Empirical Evaluation & Benchmark Comparison

A strict chronological embargoed split was evaluated across the pooled 8-coin panel dataset (5,544 rows: 3,768 train, 832 validation, 832 out-of-sample hold-out test days with 7-day embargo gaps to eliminate temporal lookahead leakage).

### Multi-Asset Panel Hold-Out Benchmark (832 Observations Across 8 Cryptocurrencies)
| Model Configuration | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | Empirical Evaluation & Justification |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 16.4343 | 11.7507 | 0.0265 | Predicts $\hat{y}_{t+7} = \text{CurrentAPI}_t$ (today's score persists into the future) |
| **Structural Carry-Forward (CarryAPI)** | 14.9251 | **10.4458** | 0.1971 | Strong benchmark; matches tuned model on MAE due to 65% target window overlap |
| **Ridge Regression (L2)** | 15.3681 | 11.1993 | 0.1487 | Linear baseline; underfits piecewise target bounds |
| **Default XGBoost (Untuned)** | 16.9939 | 12.4558 | -0.0409 | Severely overfits noisy crypto series; produces negative $R^2$ |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | 10.4688 | **0.2274** | **Best RMSE (lowest RMSE 14.64, ties carry-forward on MAE 10.45 vs 10.47, highest R² 0.227)** |

> **Evaluation Insight:** Optuna-tuned XGBoost achieves the strongest overall performance on RMSE (14.64) and $R^2$ (0.227) on the multi-asset panel hold-out. The structural carry-forward baseline matches the tuned model on MAE (10.45 vs 10.47) due to 65% window overlap, while tuned XGBoost provides lower quadratic loss (RMSE 14.64 vs 14.93) and higher explained variance ($R^2$ 0.227 vs 0.197). On per-token evaluation, the model outperforms naive persistence on 7 of 8 cryptocurrencies (with XMR being 17% worse due to privacy asset divergence). XGBoost provides native routing for missing values during peer microservice cold starts and outages, maintaining prediction error within +0.6 to +0.8 MAE points under single-peer downtime.

> **Platform Reproducibility Note:** When executing under identical pinned dependencies (`numpy==2.5.4`, `xgboost==3.3.0`, `optuna==4.9.0`), underlying BLAS and multi-threading differences across operating systems (e.g., macOS Darwin vs Linux) can lead Optuna's search trajectories to select different candidate trials under identical random seeds. For example, in a clean Linux build, Optuna selected 550 trees achieving a test RMSE of 14.32 and R² of 0.261 (compared to 150 trees, RMSE 14.64, and R² 0.227 on macOS). Teaching staff executing on different architectures may observe minor parameter variations within this high-performing basin.

### Optuna Search Space & Hyperparameter Optimization
To prevent temporal data leakage during hyperparameter selection, tuning was conducted with **40 Optuna trials** using a Tree-structured Parzen Estimator (TPE) on the embargoed validation partition.

#### Search Space Specification
| Hyperparameter | Type | Search Space Range | Justification |
| :--- | :--- | :--- | :--- |
| `n_estimators` | Integer | `[100, 600]`, step 50 | Controls ensemble capacity without causing excessive compute latency |
| `max_depth` | Integer | `[2, 6]` | Restricts shallow trees to prevent memorization of noise in financial series |
| `learning_rate` | Float | `[0.01, 0.20]` (log scale) | Shrinkage step size balancing smooth convergence and learning speed |
| `subsample` | Float | `[0.6, 1.0]`, step 0.1 | Stochastic row subsampling per boosting iteration to reduce variance |
| `colsample_bytree` | Float | `[0.6, 1.0]`, step 0.1 | Feature subsampling to decorrelate individual regression trees |
| `min_child_weight` | Integer | `[1, 8]` | Minimum sum of instance weight in leaf to avoid isolated outlier leaves |
| `reg_alpha` (L1) | Float | `[0.001, 10.0]` (log scale) | L1 regularization promoting feature selection and sparsity |
| `reg_lambda` (L2) | Float | `[0.001, 10.0]` (log scale) | L2 regularization penalizing extreme leaf weights on high volatility days |

#### Optimal Hyperparameters Selected
```json
{
  "n_estimators": 150,
  "max_depth": 2,
  "learning_rate": 0.01887,
  "subsample": 0.6,
  "colsample_bytree": 0.9,
  "min_child_weight": 4,
  "reg_alpha": 0.9627,
  "reg_lambda": 0.0312
}
```

### Normalized Feature Importance
Feature importance derived from the final serialized XGBoost regressor (normalized gain):
1. **`TrendStrength` (Student B):** **45.74%**
2. **`Return20` (Student A):** **36.65%**
3. **`RelativeVolume` (Student D):** **9.69%**
4. **`Volatility20` (Student C):** **7.92%**

---

## 🤖 Student A FastAPI Microservice Architecture

The service exposes 5 production endpoints compliant with the assignment contract:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API self-documentation, project overview, and route registry |
| `GET` | `/health` | Health probe verifying service and model availability |
| `POST` | `/features` | Returns Student A owned features (`DailyReturn`, `Return5`, `Return20`, `Momentum`) |
| `POST` | `/predict` | Generates 7-day API numerical prediction with missing-value resilience |
| `GET` | `/model-metadata` | Exposes target description, algorithm, forecast horizon, and feature importances |

### Example Request (`POST /predict`):
```json
{
  "token": "BTC",
  "forecast_horizon": 7
}
```

### Example Response (`POST /predict`):
```json
{
  "prediction": 59.32,
  "forecast_horizon": 7,
  "prediction_date": "2026-10-09",
  "model_used": "XGBoost Regressor",
  "token": "BTC"
}
```

---

## 🛠 Local Setup & Reproduction

### 1. Install Dependencies
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest tests/ -q
```
Verifies component clipping, performance band mapping, feature calculations, embargoed date splits, and missing-value resilience for both Student A and Student B (18 tests passing).

### 3. Run Data Ingestion & Model Training Pipeline
```bash
python -m src.student_a.train
```
Fetches/loads Kraken daily candles, computes owned features, runs 40 Optuna TPE trials, performs feature ablation and peer outage resilience tests, and exports serialized model artefacts to `models/student_a/student_a_xgboost_api.joblib` and `models/student_a/metadata.json`.

### 4. Run the Interactive Experiment Notebook
```bash
jupyter lab notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb
```
Follows the UTS experiment template with all 164 cells fully executed, producing 17 publication-quality figures in `reports/figures/student_a/`.

### 5. Run the FastAPI Microservice Locally
```bash
cd 36120-26SP-AT3-Group06-StudentA-api
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation is accessible at `http://localhost:8000/docs` (10 unit tests pass in `36120-26SP-AT3-Group06-StudentA-api/tests/test_api.py`).

---

## ☁ Render Cloud Deployment Guide (Student A API)
1. In the [Render Dashboard](https://dashboard.render.com/), create a **New Web Service**.
2. Connect this repository branch: `Student_A_26040826`.
3. Set configuration:
   - **Environment:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
4. Deploy the service and record the public deployment URL for the final report.

---

## Student B: Market Risk Analytics

| | |
|---|---|
| Student | Dhruv Sharma (25974991) |
| Target | Market Risk Index (MRI) at t+7, regression on a 0-100 scale |
| Algorithm | LightGBM Regressor (`lightgbm==4.6.0`), Optuna (`optuna==4.9.0`), 100 TPE trials |
| Notebook | `notebooks/36120_26SP_AT3_Group06_StudentB_25974991_experiment.ipynb` (course AT3 experiment template) |
| Code | `src/student_b/` (`data.py`, `features.py`, `modeling.py`, `train.py`), tests in `tests/test_student_b.py` |
| Artefacts | `models/student_b/student_b_lgbm_mri.joblib`, `models/student_b/student_b_metadata.json` |
| API | [36120-26SP-AT3-Group06-StudentB-25974991-api](https://github.com/OPSdrag/36120-26SP-AT3-Group06-StudentB-25974991-api), deployed at https://at3-group06-studentb-mri-api.onrender.com |

### Reproduce

Python 3.12.13 was used.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests -q                                   # loaders, feature formulas, target alignment, embargoed splits, outage masking
jupyter lab notebooks/36120_26SP_AT3_Group06_StudentB_25974991_experiment.ipynb   # Run All, about 10 minutes on a laptop
python -m src.student_b.train                     # headless: rebuilds models/student_b_* from the committed data
```

**Data.** Two sources, each with one job:

* **Provided dataset** (`data/raw/coinmarketcap/<TOKEN>/`, the course CoinMarketCap exports, 2014-11-27 to
  2025-12-31, 28,784 unique token-days): training and validation. The loader skips
  6 empty yearly files, removes 1148 duplicated boundary rows and reindexes to a daily calendar,
  because XLM has no 2023 export (332 missing days).
* **Kraken public OHLC API**: the 2026 test period and all live inference. Kraken serves only the latest 720 days, so
  the pull used here is committed as `data/raw/student_b/kraken_ohlcv_daily.csv`; set `REFRESH_DATA = True` in the
  notebook, or run `python -m src.student_b.train --refresh`, to rebuild it (test numbers will then change).

Over their 14-month overlap the two sources agree on MRI with correlation 0.9987 (median difference
0.15 points), which is why the model can be trained on one and served with the other. Processed
splits are written to `data/processed/student_b/`, figures to `reports/figures/student_b/` and tables to `reports/student_b/`.

### Approach

* **Target:** `MRI(t+7)` built with the brief's formula, paired by calendar date per token.
* **Features:** `Return20` (Student A) and `Volatility20`, `MaxPrice20`, `GR` (Student C); `MaxPrice20` enters as the
  scale-free `DrawdownRisk`; `CurrentMRI`; and four **carry-window features** over the 13 days of the t+7 window that
  are already known (`Volatility13`, `Drawdown13`, `Return13`, `CarryMRI`).
* **Formulation:** LightGBM predicts the correction `MRI(t+7) − CarryMRI(t)`; the forecast is
  `clip(CarryMRI + correction, 0, 100)`, so the model cannot be stranded by a regime outside its training range.
* **Validation:** train 2014-12-17 to 2024-04-22 and validation 2024-04-30 to
  2025-12-24 (provided data), test 2026-01-08 to 2026-10-02 (Kraken API, scored once), with
  7-day embargoes; Optuna minimises MAE over 5 embargoed expanding-window folds of the training period.
* **Missing peers:** 25% masked copies of the training rows per outage scenario, so LightGBM's native missing-value
  handling is learned rather than defaulting NaN to 0.

### Optuna search space and best parameters

| Parameter | Search space | Best |
|---|---|---|
| objective | {L2, Huber, L1} | regression_l1 |
| n_estimators | 100-1500 (step 50) | 400 |
| learning_rate | 0.005-0.2 (log) | 0.0087 |
| num_leaves | 4-64 (log) | 6 |
| max_depth | 2-10 | 8 |
| min_child_samples | 10-300 (log) | 300 |
| subsample | 0.5-1.0 | 0.915 |
| colsample_bytree | 0.5-1.0 | 0.845 |
| reg_alpha | 1e-4 to 10 (log) | 0.1867 |
| reg_lambda | 1e-4 to 10 (log) | 0.0019 |

Best CV MAE 7.485 (CarryMRI anchor alone 7.842, persistence
9.459, best tuned direct LightGBM 7.554).

### Results

| Model | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Persistence, MRI(t) | 7.36 | 6.35 | 9.35 | 0.62 |
| Carry-forward, CarryMRI(t) | 6.35 | 5.32 | 8.18 | 0.71 |
| LightGBM default, direct | 7.85 |  |  |  |
| LightGBM Optuna, direct | 6.09 |  |  |  |
| Ridge, anchored | 6.56 |  |  |  |
| **LightGBM Optuna, anchored (deployed)** | **6.08** | **5.14** | **7.94** | **0.73** |

Paired block bootstrap on the test period: MAE difference -1.20 against persistence (95% CI -2.54 to -0.27) and -0.18 against the carry-forward baseline (95% CI -0.33 to -0.04). The same configuration trained only on Kraken's 2024-2025 window scores test MAE
5.28, so the longer provided history improves the model. Losing Student A, Student C or both changes
test MAE by at most a few hundredths of a point. The notebook documents every step and the reasoning behind the final
model choice.

## Student D — Trading Opportunity Rating (24998534)

Student D's reproducible work is in `src/student_d/`, the executed official-template notebook `notebooks/36120_26SP_AT3_Group06_StudentD_24998534_experiment.ipynb`, `tests/test_student_d.py`, `models/student_d/student_d_lgbm_tor.joblib`, `models/student_d/student_d_metadata.json`, and `reports/student_d/`. The five-class t+7 target follows the Canvas TOR formula exactly; the model inputs are Return20 (A), MA5/MA20 (B), Volatility20 (C), and RelativeVolume (D). Student D also owns SMA20(Volume). Gaps are calendarized before rolling windows, and all time splits embargo seven-day labels.

To reproduce with Python 3.12: install `requirements.txt`, then run `python -m src.student_d.train --trials 20` from this repository root and `pytest -q tests/test_student_d.py`. The training script reads the committed course CoinMarketCap files and the committed Kraken daily snapshot; `scripts/build_student_d_notebook.py` fills a copy of the official template, and `scripts/execute_student_d_notebook.py` runs it using the registered `uts-at3-student-d` kernel. The API production service lives in the separate private Student D repository, not in this shared experiments app.

The held-out 2026 Kraken macro-F1 is 0.4847 on 2,144 rows, just below current-class persistence at 0.4909. With Student A's Return20 missing it falls to 0.2150; the API therefore reports a degraded forecast and does not use stale peer values. These results support an analyst-facing demonstration with clear limitations, **not** automated investment decisions or a claim of economic uplift. Full method and business discussion are in `reports/Student_D_TOR_Report.md`.
