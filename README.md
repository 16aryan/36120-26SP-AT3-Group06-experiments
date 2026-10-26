# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## 🟢 Student A: Asset Performance Analytics (Aryan Goel - 26040826)

---

## 👥 Group 06 Team Profile & Task Allocation
- **Group:** Group 06 (UTS 36120 Spring 2026)
- **Student A:** Aryan Goel (ID: `26040826`) – Asset Performance Analytics (Target: API, XGBoost Regressor) – branch `Student_A_26040826`
- **Student B:** Dhruv Sharma (ID: `25974991`) – Market Risk Analytics (Target: MRI, LightGBM Regressor) – branch `Student_B_25974991`
- **Student C:** Trend Detection Analytics (Target: TC, XGBoost Classifier) – Deployed API: `https://three6120-26sp-at3-group06-studentc.onrender.com`
- **Student D:** Kang Fu (ID: `24998534`) – Trading Opportunity Analytics (Target: TOR, LightGBM Classifier) – Deployed API: `https://three6120-26sp-at3-group06-studentd.onrender.com`

---

### 👤 Student A Executive Profile & System Architecture
- **Student Name:** Aryan Goel
- **Student ID:** 26040826
- **Assigned Role:** Student A – Asset Performance Analytics
- **Assigned Target Variable:** Asset Performance Index (API, continuous composite index on a 0.0 – 100.0 scale)
- **Problem Formulation:** Multi-asset continuous numerical regression at forecast horizon $t+7$
- **Primary Algorithm:** Optuna-Tuned Extreme Gradient Boosting Regressor (`xgboost==3.3.0`, 150 shallow regularized trees)
- **Validation Protocol:** 5-Fold Expanding-Window TimeSeriesSplit with 7-Day Embargoed Hold-Out Gaps
- **Evaluation Dataset:** 8-cryptocurrency pooled daily panel (`BTC`, `ETH`, `SOL`, `XRP`, `DOGE`, `XMR`, `XLM`, `TRX`) spanning 5,544 token-days
- **Triple-Repository Architecture:**
  1. **Experiments Repo:** [36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments) (`Student_A_26040826`)
  2. **FastAPI Microservice Repo:** [36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api)
  3. **Streamlit Frontend Repo:** [36120-26SP-AT3-Group06-streamlit](https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit)
- **Live Production API:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
- **Interactive API Docs (Swagger):** [https://three6120-26sp-at3-group06-studenta.onrender.com/docs](https://three6120-26sp-at3-group06-studenta.onrender.com/docs)
- **Health Check Endpoint:** [https://three6120-26sp-at3-group06-studenta.onrender.com/health](https://three6120-26sp-at3-group06-studenta.onrender.com/health)
- **Live Streamlit Application:** [https://36120-26sp-at3-group06-app-aml.streamlit.app/](https://36120-26sp-at3-group06-app-aml.streamlit.app/)

---

## 🎯 Task Objectives, Horizon ($t+7$), & Zero-Leakage Architecture

The primary analytical objective for Student A within Group 06's collaborative cryptocurrency intelligence mesh is to construct, optimize, evaluate, and deploy an automated regression model forecasting the **Asset Performance Index (API)** of cryptocurrencies **7 calendar days into the future**:
$$\hat{y}_t = \widehat{\text{API}}_{t+7}$$

### 1. Leakage Prevention Architecture
1. **True Predictive Problem ($t+7$ Shift):** The target variable aligns feature vectors at calendar date $t$ with ground truth market states realized strictly at date $t+7$. Features at day $t$ utilize strictly closed-candle observations $\le t$.
2. **Embargoed Temporal Partitioning:** A 7-day chronological buffer is enforced between the training set (2024-10-20 to 2025-12-31, 3,768 rows), validation set (2026-01-08 to 2026-05-18, 832 rows), and hold-out test set (2026-05-26 to 2026-10-02, 832 rows). This completely eliminates serial lookahead leakage arising from 20-day rolling indicators overlapping split boundaries.
3. **Truncation of Real-Time Ground Truth:** The most recent 7 days of live Kraken candles are excluded from model training because their future target ground truth has not yet materialized in market history.

---

## 📐 Mathematical Target Formulation & Worked Example

### 1. Composite Asset Performance Index (API) Equation
The Asset Performance Index evaluates momentum, trend alignment, trading volume participation, and downside price stability:
$$\text{API}_t = 100 \times \left(0.40 \cdot \text{RS}_t + 0.30 \cdot \text{TS}_t + 0.20 \cdot \text{RV}_t + 0.10 \cdot \text{PS}_t\right)$$

Where:
* **Return Strength ($\text{RS}_t$, 40% Weight):**
  $$\text{RS}_t = \text{clip}\left(\frac{\text{Return20}_t + 0.20}{0.40}, 0.0, 1.0\right)$$
  Calibrated over a $\pm 20\%$ 20-day return boundary.
* **Trend Strength ($\text{TS}_t$, 30% Weight):**
  $$\text{TS}_t = \text{clip}\left(\frac{\text{TrendStrength}_t + 0.10}{0.20}, 0.0, 1.0\right)$$
  Calibrated over a $\pm 10\%$ moving average divergence ($\text{MA5}/\text{MA20} - 1.0$).
* **Relative Volume ($\text{RV}_t$, 20% Weight):**
  $$\text{RV}_t = \frac{\min(\text{RelativeVolume}_t, 2.0)}{2.0}$$
  Evaluates volume participation normalized against a 20-day moving average.
* **Price Stability ($\text{PS}_t$, 10% Weight):**
  $$\text{PS}_t = 1.0 - \text{Volatility20}_t$$
  Where $\text{Volatility20}_t$ is the 20-day rolling standard deviation of daily returns.

### 2. Concrete Worked Calculation Example
Given the following real-world market input vector:
* $\text{Return20}_t = +0.064$ (+6.4% 20-day return)
* $\text{TrendStrength}_t = +0.030$ (+3.0% MA5 above MA20)
* $\text{RelativeVolume}_t = 1.100$ (10% above 20-day volume SMA)
* $\text{Volatility20}_t = 0.040$ (4.0% daily return volatility)

**Step-by-step scoring:**
1. $\text{RS} = \frac{0.064 + 0.20}{0.40} = \frac{0.264}{0.40} = 0.6600$
2. $\text{TS} = \frac{0.030 + 0.10}{0.20} = \frac{0.130}{0.20} = 0.6500$
3. $\text{RV} = \frac{\min(1.100, 2.0)}{2.0} = \frac{1.100}{2.0} = 0.5500$
4. $\text{PS} = 1.0 - 0.040 = 0.9600$
5. **Weighted Composite Index:**
   $$\text{API}_t = 100 \times \left(0.40 \cdot 0.6600 + 0.30 \cdot 0.6500 + 0.20 \cdot 0.5500 + 0.10 \cdot 0.9600\right)$$
   $$\text{API}_t = 100 \times \left(0.2640 + 0.1950 + 0.1100 + 0.0960\right) = 100 \times 0.6650 = \mathbf{66.50 / 100}$$

Performance bands:
* $\text{API} \ge 70.0$: **High Outperformance Expected**
* $50.0 \le \text{API} < 70.0$: **Moderate / Stable Outlook** (Score 66.50 falls here)
* $\text{API} < 50.0$: **Defensive / Underperformance Risk**

---

## 🌐 Feature Engineering & Cross-Service Ownership

| Feature Name | Feature Owner | Technical Formula | Producer Microservice Route | Operational Role |
| :--- | :---: | :--- | :--- | :--- |
| **`DailyReturn`** | **Student A** | $(C_t - C_{t-1}) / C_{t-1}$ | `POST /features` (Owned) | Baseline daily percentage return |
| **`Return5`** | **Student A** | $(C_t - C_{t-5}) / C_{t-5}$ | `POST /features` (Owned) | Short-term momentum tracking |
| **`Return20`** | **Student A** | $(C_t - C_{t-20}) / C_{t-20}$ | `POST /features` (Owned) | **Primary Model Input & Target Component (40%)** |
| **`Momentum`** | **Student A** | $C_t - C_{t-20}$ | `POST /features` (Owned) | Absolute dollar displacement metric |
| **`TrendStrength`**| Student B | $(\text{MA5}_t / \text{MA20}_t) - 1.0$ | Peer HTTP `POST /features` | **Primary Model Input (30% weight component)** |
| **`Volatility20`** | Student C | $\text{std}_{20}(\text{DailyReturn})$ | Peer HTTP `POST /features` | **Primary Model Input (10% weight component)** |
| **`RelativeVolume`**| Student D | $V_t / \text{SMA20}(V)_t$ | Peer HTTP `POST /features` | **Primary Model Input (20% weight component)** |

---

## 📊 Empirical Multi-Model Benchmark Comparison

Evaluation conducted on **832 unseen hold-out observations** across 8 cryptocurrencies with a 7-day chronological embargo:

| Model Architecture | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | High Recall $\uparrow$ | Architectural Role & Empirical Justification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 16.4343 | 11.7507 | 0.0265 | **0.6544** | Predicts $\hat{y}_{t+7} = \text{API}_t$ (assumes zero mean reversion or regime shift) |
| **Structural Carry-Forward (CarryAPI)** | 14.9251 | **10.4458** | 0.1971 | 0.5749 | Exploits the 65% temporal overlap inherent in 20-day rolling windows |
| **Ridge Regression (L2)** | 15.3681 | 11.1993 | 0.1487 | 0.2508 | Linear regularized baseline; underfits non-linear clipping boundaries |
| **Default XGBoost (Untuned)** | 16.9939 | 12.4558 | -0.0409 | 0.4985 | Severely overfits noisy financial series ($R^2 < 0$) |
| **Optuna-Tuned XGBoost (Production Champion)** | **14.6402** | 10.4688 | **0.2274** | 0.4679 | **Lowest RMSE (14.64), highest variance explained ($R^2=0.227$), competitive MAE** |

### Empirical Insights:
1. **Superior Quadratic Error Reduction:** The production Optuna XGBoost model reduces Test RMSE by **1.79 points** (-10.9%) compared to naive persistence, avoiding severe tail forecast errors.
2. **Carry-Forward Parity on MAE:** The structural carry-forward baseline achieves MAE 10.45 vs XGBoost's 10.47 due to 13 of the 20 days in the rolling target window already being fixed at day $t$. However, XGBoost delivers substantially higher explained variance ($R^2 = 0.227$ vs $0.197$) by accurately capturing non-linear boundary interactions.
3. **Regularization Rationale:** Restricting `max_depth=2` (shallow stumps) and introducing strong shrinkage ($\alpha = 0.9627$) prevents tree ensembles from memorizing idiosyncratic market noise, lifting test $R^2$ from $-0.0409$ (untuned) to $+0.2274$ (tuned).

---

## 🛡️ Peer Microservice Outage Resilience & Fault Tolerance

To guarantee zero service downtime in distributed microservice deployments, the model natively tolerates missing peer inputs:

| Outage Scenario | Simulated Peer Failure | Test RMSE | Test MAE | Test $R^2$ | Operational Resilience State |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **All Peers Operational** | None (Normal Execution) | **14.6402** | **10.4688** | **0.2274** | **Full Feature Precision (100% telemetry)** |
| **Student D Offline** | `RelativeVolume = NaN` | 14.5990 | 10.5800 | 0.2318 | Negligible degradation (+0.11 MAE impact) |
| **Student C Offline** | `Volatility20 = NaN` | 15.8142 | 11.0973 | 0.0986 | Graceful degradation (+0.63 MAE impact) |
| **Student B Offline** | `TrendStrength = NaN` | 19.2183 | 16.5384 | -0.3313 | Handled gracefully via native tree NaN branch routing |
| **All Peers Offline** | Peer Services Sleeping | 20.8340 | 18.0406 | -0.5645 | **Zero HTTP crashes; 200 OK returned via fallback** |

---

## ⚙️ Optuna Hyperparameter Optimization Specification

Hyperparameter tuning was conducted across **40 trials** using a Tree-structured Parzen Estimator (TPE) under 5-Fold `TimeSeriesSplit` cross-validation:

| Hyperparameter | Type | Search Space Range | Optimal Champion Value | Mathematical Justification |
| :--- | :--- | :--- | :---: | :--- |
| `n_estimators` | Integer | `[100, 600]`, step 50 | **150** | Sufficient ensemble depth without computational latency |
| `max_depth` | Integer | `[2, 6]` | **2** | Restricts trees to shallow decision stumps, avoiding overfitting |
| `learning_rate` | Float | `[0.008, 0.20]` (log scale) | **0.01887** | Conservative shrinkage ensuring smooth gradient descent |
| `subsample` | Float | `[0.6, 1.0]`, step 0.1 | **0.60** | High stochastic row subsampling promoting variance reduction |
| `colsample_bytree` | Float | `[0.5, 1.0]`, step 0.1 | **0.90** | Feature bagging to decorrelate individual boosted trees |
| `min_child_weight` | Integer | `[1, 10]` | **4** | Requires minimum instance weight to split, suppressing outliers |
| `reg_alpha` (L1) | Float | `[0.001, 10.0]` (log scale) | **0.9627** | Strong L1 penalty inducing sparsity across noisy features |
| `reg_lambda` (L2) | Float | `[0.001, 10.0]` (log scale) | **0.0312** | L2 shrinkage damping extreme leaf predictions |

### Serialized Feature Importance (Normalized Gain):
```
1. TrendStrength (Student B)   ████████████████████████ 45.74%
2. Return20 (Student A)        ███████████████████      36.65%
3. RelativeVolume (Student D)  █████                    9.69%
4. Volatility20 (Student C)    ████                     7.92%
```

---

## 📡 Live Production Verification Telemetry (All 8 Tokens)

Verified live against the deployed Render FastAPI microservice (`https://three6120-26sp-at3-group06-studenta.onrender.com`):

| Token | Asset Name | Live 7-Day API Forecast | Performance Band Classification | Status | Verified Provenance Sources |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **BTC** | Bitcoin | **50.85 / 100** | 🟡 Moderate / Stable Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **ETH** | Ethereum | **45.80 / 100** | 🔴 Defensive / Risk Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **SOL** | Solana | **43.64 / 100** | 🔴 Defensive / Risk Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **XRP** | Ripple | **47.49 / 100** | 🔴 Defensive / Risk Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **DOGE** | Dogecoin | **41.58 / 100** | 🔴 Defensive / Risk Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **XMR** | Monero | **63.87 / 100** | 🟡 Moderate Outperformance Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **XLM** | Stellar | **37.90 / 100** | 🔴 Defensive / Risk Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |
| **TRX** | Tron | **52.74 / 100** | 🟡 Moderate / Stable Outlook | **200 OK** | `Return20`, `TrendStrength`, `RelativeVolume`, `Volatility20` |

---

## 🛠 Local Setup, Training Pipeline, & Test Execution

### 1. Environment Installation
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Automated Test Suite Execution (12/12 Passing)
```bash
# Run complete test suite for Student A
pytest tests/test_student_a.py -v
```
Validates mathematical component clipping, performance band boundaries, feature calculation lookahead guards, embargoed date splits, XGBoost missing-value tolerance, recall bounds, and outage simulation masking (12/12 passed in 1.44s).

### 3. Model Training Pipeline Execution (Dual-Mode Supported)
Both module and direct script invocations are supported:
```bash
# Mode A: Module invocation
python -m src.student_a.train

# Mode B: Direct script invocation
python src/student_a/train.py --trials 40
```
* Fetches live daily candles from Kraken REST API.
* Preprocesses data and engineers Student A features.
* Runs 40-trial Optuna TPE optimization over 5-fold TimeSeriesSplit with 7-day embargo.
* Serializes production artefacts to `models/student_a/student_a_xgboost_api.joblib` and `models/student_a/metadata.json`.

### 4. Interactive Experimentation Notebook
```bash
jupyter lab notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb
```
Complete end-to-end execution across 124 code cells (164 total cells) with zero execution errors, outputting 17 publication-quality analytical figures to `reports/figures/student_a/`.

### 5. Report Generation Script
```bash
python scripts/generate_student_a_report.py
```
Directly outputs the complete, professionally styled Word document report to `Student_A_Asset_Performance_Analytics_Report.docx`.

---

## 📁 Student A Repository File Structure

```
36120-26SP-AT3-Group06-experiments/
├── notebooks/
│   └── 36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb # 164-cell executed experiment
├── src/student_a/
│   ├── __init__.py               # Package initializer
│   ├── data.py                   # Kraken API ingestion & caching
│   ├── features.py               # Feature calculations & target construction
│   ├── modeling.py               # Model training, evaluation, & benchmarking
│   └── train.py                  # Standalone training pipeline (module & script mode)
├── models/student_a/
│   ├── student_a_xgboost_api.joblib  # Serialized production XGBoost model
│   └── metadata.json             # Hyperparameters, metrics, & feature importances
├── tests/
│   └── test_student_a.py         # 12 automated unit tests (100% passing)
├── scripts/
│   └── generate_student_a_report.py # Automated Word report (.docx) builder
├── reports/
│   ├── Student_A_Asset_Performance_Analytics_Report.md # Full Markdown report
│   └── figures/student_a/        # 17 analytical figures and diagnostic plots
├── requirements.txt              # Pinned environment dependencies
└── README.md                     # Comprehensive project documentation
```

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
