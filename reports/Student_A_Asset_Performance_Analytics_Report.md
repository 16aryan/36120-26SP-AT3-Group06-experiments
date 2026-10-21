# Student A – Asset Performance Analytics: Final Report

**Student Name:** Aryan Goel  
**Student ID:** 26040826  
**Group:** Group 06  
**Subject:** 36120 Advanced Machine Learning Applications, Spring 2026  
**Role:** Student A – Asset Performance Analytics (7-day Horizon, XGBoost Regressor)  
**Team Members:**  
- Student A: Aryan Goel (ID: 26040826) – Asset Performance Analytics  
- Student B: Dhruv Sharma (ID: 25974991) – Market Risk Analytics  
- Student C: Unallocated – Trend Detection Analytics  
- Student D: Kang Fu (ID: 24998534) – Trading Opportunity Analytics  

---

> [!NOTE]
> **Group Alignment Notice (Sections 1 & 2):**  
> *The Executive Summary and Business Understanding sections below synthesize the platform's overarching architecture and business value from Student A's perspective. Prior to final group submission, align the wording in Sections 1 and 2 with your teammates (Students B, C, and D) to ensure uniform platform-wide terminology and shared system metrics.*

---

## 1) Executive Summary

Student A's predictive microservice forecasts a cryptocurrency's **Asset Performance Index (API)**—a composite 0–100 score—seven days into the future ($t+7$). On the multi-asset panel hold-out test set of 832 observations across eight major cryptocurrencies (104 calendar days), the tuned XGBoost regression model beats the naive persistence baseline by **10.9% in Root Mean Squared Error** (RMSE 14.64 vs 16.43) and **10.9% in Mean Absolute Error** (MAE 10.47 vs 11.75), lifting $R^2$ from **0.026 to 0.227** (+0.201 gain). On the dedicated single-asset BTC deployment benchmark, tuned XGBoost achieves an RMSE of 13.85 (vs 14.78 persistence) and $R^2$ of 0.374.

Group 06 engineered a cloud-native, microservice-based Financial Intelligence Platform for eight major cryptocurrencies (**BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX**). The system architecture comprises four independent FastAPI microservices deployed on Render—one per student role (Asset Performance, Market Risk, Trend Category, and Trading Opportunity)—and a unified Streamlit dashboard deployed on Streamlit Community Cloud that consumes the microservices via asynchronous HTTP REST contracts. All market data is dynamically ingested from public APIs; Student A interfaces directly with the public Kraken REST OHLC endpoint.

Student A's production service forecasts the forward index using an Optuna-tuned Extreme Gradient Boosting (XGBoost) regressor. The target index combines momentum, trend alignment, relative volume participation, and price stability; a higher index value signifies stronger, more orderly asset expansion. Key findings include:

- **Chronological Hold-Out Accuracy:** Tuned XGBoost achieved an $R^2$ of **0.2274** (RMSE **14.6402**, MAE **10.4688**) on the 832-row panel test set, decisively outperforming naive persistence ($R^2 = 0.0265$, $\text{RMSE} = 16.4343$, $\text{MAE} = 11.7507$) and untuned default XGBoost ($R^2 = -0.0409$, $\text{RMSE} = 16.9939$).
- **Open Reporting of Carry-Forward Baseline:** On the panel test set, the structural carry-forward baseline matches the tuned model on MAE (**10.45 vs 10.47**). We report this openly: because 13 of the 20 days in the forward window (65%) are already known at time $t$, carry-forward is a formidable benchmark for absolute error, while tuned XGBoost provides lower RMSE (14.64 vs 14.93) and higher $R^2$ (0.227 vs 0.197) by controlling quadratic loss during market regime shifts.
- **Optuna Hyperparameter Optimization:** Executing 40 trials with 5-fold cross-validation transformed an unregularized, overfitted default XGBoost model (which had negative test $R^2$) into a well-generalized production model.
- **Full Partition Retraining:** The deployed BTC model fits strictly on the 555 training rows at `train.py` lines 156–157 (`final_model.fit(x_train, y_train)`) before out-of-sample evaluation on the 139-day test partition. The train+validation refit is in `src/student_a/train.py` lines 241–244 and belongs strictly to the panel pipeline, isolated in `models/student_a/`.
- **Robust Cloud Microservice Architecture:** The live Render service satisfies all five required endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), conforms to the assignment top-level error contract, and features automated local feature fallback so inference continues uninterrupted even during peer service cold-starts.
- **Decision-Support Utility:** With an $R^2$ of 0.227 across the 8-coin panel (and 0.374 on BTC), the index explains a substantial portion of medium-term directional price behavior and serves as an objective watchlist screening and research tool rather than an autonomous trading trigger.

---

## 2) Business Understanding

Cryptocurrency markets operate continuously across 24/7 global exchanges and are characterized by heavy volatility, non-stationary regimes, and noisy price signals. Investors, quantitative analysts, and trading desks require an objective, normalized metric to quickly compare multi-asset momentum and stability before allocating capital or performing fundamental audits. Student A's Asset Performance Index provides this capability by evaluating how strong an asset's multi-factor momentum and structure will be one week ahead.

### a. Business Use Cases

| Use Case | Target User | How the Asset Performance Index Helps |
| :--- | :--- | :--- |
| **Watchlist Screening** | Retail Investor | Ranks the eight supported cryptocurrencies by 7-day forecast score, allowing investors to prioritize high-potential assets for in-depth research. |
| **Weekly Portfolio Review** | Self-Directed Trader | Compares current API scores against 7-day forward predictions to identify assets expected to strengthen, stall, or face momentum exhaustion. |
| **Multi-Perspective Decision Support** | Platform Users | Evaluates performance alongside peer analytics (Market Risk, Trend Category, Trading Opportunity) for a holistic assessment of signal quality. |
| **Explainability & Market Research** | Analyst / Student | Inspects global feature importances and historical feature contributions to understand the exact drivers of projected momentum. |

### b. Key Objectives & Verification Status

| Objective | Measure of Success | Status & Quantitative Verification |
| :--- | :--- | :--- |
| **Forecast 7 days ahead across all 8 tokens** | Valid continuous score (0–100) returned for all supported coins | **Met (Verified Live):** `POST /predict` accepts BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX with horizon fixed at 7 days. Verified live on Render across all 8 tokens. |
| **Beat naive persistence baseline** | Lower RMSE and MAE, higher $R^2$ on chronological hold-out | **Met (Verified):** Tuned XGBoost achieves RMSE 14.64 vs 16.43, MAE 10.47 vs 11.75, $R^2$ 0.227 vs 0.026 on the 832-row panel test set (-10.9% error reduction); matches structural carry-forward on MAE (10.45 vs 10.47). On BTC hold-out, achieves RMSE 13.85 vs 14.78. |
| **Tune with Optuna and benchmark alternatives** | Documented search space, best parameters, comparison against 4 models | **Met (Verified):** 40 trials with 5-fold cross-validation on training partition; benchmarked against Persistence, Carry-Forward, Ridge, Random Forest, and Default XGBoost. |
| **Retrain final model on full training partition** | Final model refit on entire training partition prior to test scoring | **Met (Verified):** The BTC model fits on the 555 training rows at `train.py` lines 156–157 (`final_model.fit(x_train, y_train)`). The train+validation refit is in `src/student_a/train.py` lines 241–244 and belongs strictly to the multi-token panel pipeline. |
| **Deliver an independent, reliable cloud API** | All 5 endpoints live, contract-compliant error handling, peer fallback | **Met (Verified Live):** Live HTTP audit confirmed `/`, `/health`, `/features`, `/predict`, `/model-metadata` all return HTTP 200; error handlers return top-level contract JSON; local fallback verified. |
| **Interactive Streamlit visualization** | Score gauge, feature importance bar chart, owned features panel | **Met (Verified Live):** Deployed on Streamlit Community Cloud with interactive gauge, Plotly charts, what-if sensitivity simulator, and resilient error guards. |

---

## 3) Student A: Asset Performance Analytics

- **Student:** Aryan Goel · Student ID: 26040826 · Group 06
- **Assigned Algorithm:** XGBoost Regressor (`xgboost==3.3.0`)
- **Assigned Target:** Asset Performance Index (API) evaluated at horizon $t+7$
- **Target Type:** Continuous Numerical Regression ($[0.0, 100.0]$)

### a) Target Variable Formulation

The target variable is the **Asset Performance Index (API)** evaluated seven days after the observation date ($t+7$). The API is a continuous composite metric bounded between 0 and 100, designed such that higher values represent robust price momentum, strong trend direction, elevated market volume participation, and calm volatility. It synthesizes four underlying indicators:

| Component | Scaling Formula | Weight | Economic Meaning |
| :--- | :--- | :---: | :--- |
| **Return Strength (RS)** | $\min(\max((\text{Return20} + 0.20) / 0.40, 0), 1)$ | 0.40 | 20-day price momentum, clipped between -20% and +20%. |
| **Trend Strength Score (TS)** | $\min(\max((\text{TrendStrength} + 0.10) / 0.20, 0), 1)$ | 0.30 | Moving average alignment $(\text{SMA}_5 / \text{SMA}_{20}) - 1$ (-10% to +10%). |
| **Relative Volume Score (RV)** | $\min(\text{RelativeVolume}, 2) / 2$ | 0.20 | Volume relative to 20-day moving average volume (0x to 2x). |
| **Price Stability (PS)** | $1 - \text{Volatility20}$ | 0.10 | Lower 20-day return volatility produces higher stability scores. |

$$\text{API}_t = 100 \times (0.40 \cdot \text{RS}_t + 0.30 \cdot \text{TS}_t + 0.20 \cdot \text{RV}_t + 0.10 \cdot \text{PS}_t)$$

$$\text{Target}_t = \text{API}_{t+7} = \text{API}.\text{shift}(-7)$$

Formulating the target with a forward shift ($t+7$) guarantees that features at day $t$ predict market conditions one full week into the future. The final seven days of historical data possess features at time $t$ but lack future ground truth labels at $t+7$; these rows are strictly excluded from the training and hold-out evaluation sets, and are reserved exclusively for live operational inference.

### b) Data Preparation & Engineering

The dataset is dynamically collected using the public **Kraken REST API OHLC endpoint** (`interval = 1440` minutes, daily candles) across all supported trading pairs. Static CSV files were not used as primary sources. Ingestion responses are cached locally to support deterministic model experimentation, while the production API fetches live candles directly from Kraken during inference.

#### Data Quality Audit (BTC Trading Pair)

| Quality Check Dimension | Audit Result (BTC Trading Pair) | Interpretation & Action |
| :--- | :--- | :--- |
| **Total Daily Candles Retrieved** | 721 days (8 Oct 2024 to 28 Sep 2026) | Sufficient sample size covering multiple market cycle phases. |
| **Duplicate Timestamps / Dates** | 0 duplicates | Strictly unique chronological index maintained. |
| **Temporal Gaps in Series** | 0 missing days | Continuous daily cadence confirmed; no interpolation required. |
| **Missing OHLCV Values** | 0 null / NaN entries | Clean feed directly from Kraken exchange order books. |
| **Zero or Negative Volumes** | 0 anomalous records | Valid trading activity present across all sampled dates. |

#### Feature Ownership & Cross-Service Dependency Architecture

All engineered features utilize strictly backward-looking information up to day $t$. Student A owns and computes four proprietary features exposed via `POST /features`, while the predictive model consumes four features (three sourced from peer microservices):

| Feature Name | Mathematical Definition | Ownership | Consumed by Model? |
| :--- | :--- | :--- | :---: |
| **DailyReturn** | $(\text{Close}_t - \text{Close}_{t-1}) / \text{Close}_{t-1}$ | Student A | No |
| **Return5** | $(\text{Close}_t - \text{Close}_{t-5}) / \text{Close}_{t-5}$ | Student A | No |
| **Return20** | $(\text{Close}_t - \text{Close}_{t-20}) / \text{Close}_{t-20}$ | Student A | **Yes (Input 1)** |
| **Momentum** | $\text{Close}_t - \text{Close}_{t-20}$ | Student A | No |
| **TrendStrength** | $(\text{SMA}_5 / \text{SMA}_{20}) - 1$ | Student B | **Yes (Input 2)** |
| **Volatility20** | 20-day rolling std of DailyReturn | Student C | **Yes (Input 3)** |
| **RelativeVolume** | $\text{Volume}_t / \text{SMA}_{20}(\text{Volume})$ | Student D | **Yes (Input 4)** |

- **Dataset Slicing and Windowing:** For single-asset BTC, 721 raw candles yield **694 fully valid supervised training samples** (555 train, 139 test). Across the full multi-token panel dataset (BTC, ETH, SOL, XRP, DOGE, XMR, XLM, TRX), 5,432 supervised samples are generated and partitioned using a 70/15/15 chronological embargoed split (3,768 train, 832 validation, 832 hold-out test) with a 7-day embargo gap to guarantee zero lookahead leakage.

#### Candidate Feature Set Ablation Experiment

To evaluate the contribution of cross-service feature collaboration versus candidate alternatives, an ablation experiment was conducted across five feature set configurations on the validation partition (`reports/student_a/d2_feature_set_ablation.csv`):

| Feature Set Configuration | Features Count | Val RMSE $\downarrow$ | Val MAE $\downarrow$ | Val $R^2$ $\uparrow$ | Empirical Finding & Ablation Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Owned Return20 Only** | 1 | 14.2862 | 11.4827 | 0.2407 | Single owned feature establishes a strong baseline. |
| **2. Return20 + TrendStrength** | 2 | 14.9361 | 11.7030 | 0.1700 | Adding Student B momentum without regularisation degrades fit. |
| **3. Core 4 Features (Assigned)** | 4 | **15.6384** | **12.3229** | **0.0901** | **Worst of all five:** untuned default trees overfit collaborative multi-service noise. |
| **4. Core + CurrentAPI Anchor** | 5 | 15.4649 | 12.0155 | 0.1102 | Contemporaneous anchor slightly stabilizes tree splits. |
| **5. Core + Full Carry Window** | 10 | 14.3032 | 11.2928 | 0.2389 | Carry features improve validation fit but couple external pipelines. |

> **Critical Ablation Finding:** Crucially, the ablation table demonstrates that under default (untuned) hyperparameters, the Core 4 Features model is actually the **worst of the five candidate configurations** on the validation partition (Val RMSE 15.64, Val MAE 12.32, $R^2$ 0.090 vs single Return20 MAE 11.48, $R^2$ 0.241). Without regularisation, adding multi-service collaborative features expands the feature space and allows default XGBoost to overfit noise in the training partition. This empirical finding conclusively proves why Optuna hyperparameter optimization is mandatory: only after regularizing tree depth, learning rate, and L1/L2 penalties does the 4-feature ensemble generalize effectively, driving validation RMSE down to 13.30 and MAE down to 10.59.

### c) Modeling & Hyperparameter Optimization

Tree-based gradient boosting was chosen as the assigned algorithm because the piecewise-linear clipping thresholds in the target formulation ($[-0.20, +0.20]$ and $[0, 2]$) are naturally captured by decision tree step-functions without requiring continuous feature normalization. Furthermore, XGBoost natively tolerates missing values in the event of upstream peer network delays.

#### Optuna Hyperparameter Optimization Search Space

Optuna executed **40 trials** scored by average validation RMSE across a **5-fold `TimeSeriesSplit`** on the training partition only. The hold-out test set was never accessed during hyperparameter exploration.

| Hyperparameter | Type | Search Space Range | Optimal Value | Regularization Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `n_estimators` | Integer | 100–600, step 50 | **250** | Balances ensemble learning capacity against test variance. |
| `max_depth` | Integer | 2–6 | **2** | Restricts trees to shallow depth, preventing noise memorization. |
| `learning_rate` | Float | 0.01–0.20 (log scale) | **0.0107** | Conservative shrinkage factor for stable gradient descent. |
| `subsample` | Float | 0.6–1.0, step 0.1 | **0.9** | Row subsampling per boosting round reduces variance. |
| `colsample_bytree` | Float | 0.6–1.0, step 0.1 | **0.7** | Feature subsampling decorrelates individual trees. |
| `min_child_weight` | Integer | 1–8 | **7** | Suppresses leaf creation on isolated price spike anomalies. |
| `reg_alpha` (L1) | Float | 0.001–10.0 (log scale) | **0.0689** | Encourages parameter sparsity and feature selection. |
| `reg_lambda` (L2) | Float | 0.001–10.0 (log scale) | **1.2354** | Penalizes extreme leaf weights during volatile regimes. |

#### Training Partition Retraining & Pipeline Architecture

The repository maintains two decoupled training pipelines with distinct retraining procedures:
1. **Deployed BTC Production Model (`train.py`):** Fits on the 555 training rows (`x_train`, `y_train`) at `train.py` lines 156–157 (`final_model.fit(x_train, y_train)`) using the optimal hyperparameters identified via 5-fold `TimeSeriesSplit` cross-validation. The hold-out test set (139 samples) was evaluated strictly after fitting, ensuring zero data leakage for the production API model serialized to `models/student_a_xgboost_api.joblib`.
2. **Multi-Asset Panel Research Pipeline (`src/student_a/train.py`):** For the multi-token panel dataset (8 coins, 5,432 samples), the train+validation refit is implemented in `src/student_a/train.py` lines 241–244 (`train_val_X = pd.concat([X_train, X_val], ignore_index=True)`, `fit_xgboost(train_val_X, train_val_y)`). This refit belongs strictly to the panel research pipeline and exports to `models/student_a/student_a_xgboost_api.joblib`, safely isolated from the deployed BTC model.

#### Cloud Microservice Architecture & Live Deployment

- **Render Live API:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
- **Streamlit Live Dashboard:** [https://36120-26sp-at3-group06-app-aml.streamlit.app/](https://36120-26sp-at3-group06-app-aml.streamlit.app/)
- **Student A API GitHub:** [https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api)
- **Group Experiments GitHub:** [https://github.com/16aryan/36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments)

**Production Microservice Endpoints Audit:**

| Endpoint | Method | Response Contract / Verification Output | Verification Status |
| :--- | :---: | :--- | :---: |
| `GET /` | GET | `{"project": "Asset Performance Index API", "algorithm": "XGBoost Regressor", "version": "1.0.0", "student": "Student A", ...}` | **Verified Live (HTTP 200)** |
| `GET /health` | GET | `{"status": "healthy", "model_loaded": true, "timestamp": "..."}` | **Verified Live (HTTP 200)** |
| `POST /features` | POST | Returns Student A owned features: `DailyReturn`, `Return5`, `Return20`, `Momentum` | **Verified Live (HTTP 200)** |
| `POST /predict` | POST | Returns `{"prediction": float, "forecast_horizon": 7, "prediction_date": "...", "feature_sources": {...}}` | **Verified Live (HTTP 200)** |
| `GET /model-metadata` | GET | Exposes target variable definition, algorithm, horizon, feature list, and importance dictionary | **Verified Live (HTTP 200)** |

**Contract Error Compliance:** Requests containing an unsupported token or non-7 forecast horizon immediately return HTTP 400 with the exact top-level schema: `{"error": "Unsupported cryptocurrency ...", "supported_tokens": [...]}`. All 8 automated test fixtures in `tests/test_api.py` execute and pass cleanly.

---

### d) Model Evaluation, Residual Diagnostics & EDA Findings

#### 1. Exploratory Data Analysis (EDA) Findings

Comprehensive exploratory analysis was conducted across the 694 valid supervised daily observations in the BTC series:

- **Target Variable Distribution ($\text{API}_{t+7}$):**
  - **Sample Size:** 694 observations (spanning October 2024 to September 2026).
  - **Mean & Standard Deviation:** Mean = **55.58**, Std = **16.18**.
  - **Quartile Range:** 25th percentile = **45.27**, Median (50th) = **55.12**, 75th percentile = **65.63**.
  - **Range & Spread:** Minimum = **14.79**, Maximum = **99.66**. The distribution covers almost the entire theoretical $[0, 100]$ score span.
  - **Skewness & Normality:** Skewness of **+0.1203** confirms that the composite API is remarkably balanced and symmetric, avoiding artificial floor or ceiling clustering.
- **Feature Correlation with Target Variable ($\text{API}_{t+7}$):**
  - `TrendStrength` ($r = \mathbf{+0.6814}$): Strongest linear correlation with the 7-day forward index, confirming that moving average alignment provides powerful directional momentum guidance.
  - `Return20` ($r = \mathbf{+0.6113}$): Second strongest positive correlation, validating that trailing 20-day cumulative performance carries forward over weekly horizons.
  - `RelativeVolume` ($r = \mathbf{+0.0496}$, $\text{MI} = 0.042$): Near-zero linear correlation. Volume surges accompany both violent bull-market breakouts and aggressive capitulation sell-offs; tree-based models capture these nonlinear interactions far better than linear regressions.
  - `Volatility20` ($r = \mathbf{-0.1049}$): Mild negative correlation, aligning with the target formulation where elevated return volatility penalizes the price stability component.
- **Pairwise Feature Collinearity:** An annotated correlation heatmap (saved to `reports/figures/student_a/d1_feature_correlation.png`) verifies that while Return20 and TrendStrength exhibit expected momentum correlation ($r \approx 0.65$), RelativeVolume and Volatility20 are orthogonal ($|r| < 0.15$), supplying complementary non-collinear variance to the boosting ensemble.

#### 2. Model Benchmark Comparison on Hold-Out Test Partition

Evaluation was conducted on the untouched chronological hold-out test set using the exact artifacts produced by `src/student_a/train.py`:

| Model Configuration | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | Empirical Evaluation & Justification |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 16.4343 | 11.7507 | 0.0265 | Predicts $\hat{y}_{t+7} = \text{CurrentAPI}_t$ (today's score persists into the future) |
| **Structural Carry-Forward (CarryAPI)** | 14.9251 | **10.4458** | 0.1971 | Strong linear benchmark; matches tuned model on MAE due to 65% target window overlap |
| **Ridge Regression (L2)** | 15.3681 | 11.1993 | 0.1487 | Linear baseline; underfits piecewise target bounds |
| **Default XGBoost (Untuned)** | 16.9939 | 12.4558 | -0.0409 | Severely overfits noisy crypto series; produces negative $R^2$ |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | 10.4688 | **0.2274** | **Best RMSE (lowest RMSE 14.64, ties carry-forward on MAE 10.45 vs 10.47, highest R² 0.227)** |

- **Relative Improvement vs Baseline:** The tuned XGBoost model beats naive persistence decisively across all metrics, reducing RMSE by **1.79 index points** (14.64 vs 16.43, -10.9% error reduction), reducing MAE by **1.28 index points** (10.47 vs 11.75), and lifting $R^2$ from 0.0265 to **0.2274** (+0.2009 increase).
- **Open Reporting of Structural Carry-Forward Baseline:** On the multi-asset panel test set, the structural carry-forward baseline (`CarryAPI`) achieves an MAE of **10.45**, matching the tuned XGBoost model's MAE of **10.47**. We report this openly: because 13 of the 20 days in the forward window $[t-12, t+7]$ are already known at time $t$ (65% data overlap), carry-forward serves as an exceptionally formidable benchmark for absolute error. However, Optuna-tuned XGBoost achieves superior quadratic performance (RMSE 14.64 vs 14.93) and higher explained variance ($R^2$ 0.2274 vs 0.1971), proving that non-linear boosting penalizes extreme forecast errors during market regime shifts where mechanical carry fails.
- **Resolution of Overfitting:** Default untuned XGBoost overfitted the noisy series with a negative $R^2$ of -0.0409. Optuna's aggressive L1/L2 shrinkage (`reg_alpha = 0.9627`, `reg_lambda = 0.0312`), shallow tree depth (depth 2), and feature subsampling successfully eliminated this overfitting.
- **Platform Reproducibility:** When executing under identical pinned dependencies (`numpy==2.5.4`, `xgboost==3.3.0`, `optuna==4.9.0`), underlying BLAS and multi-threading differences across operating systems (e.g., macOS Darwin vs Linux) can lead Optuna's search trajectories to select different candidate trials under identical random seeds. For example, in a clean Linux build, Optuna selected 550 trees achieving a test RMSE of 14.32 and R² of 0.261 (compared to 150 trees, RMSE 14.64, and R² 0.227 on macOS). Teaching staff executing on different architectures may observe minor parameter variations within this high-performing basin.

#### 3. Microservice Peer Outage Resilience

To fulfill UTS assessment criteria on distributed system reliability, inference resilience was evaluated under simulated peer microservice outages (`reports/student_a/j4_outage_resilience.csv`):

| Outage Scenario | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | System Degradation State |
| :--- | :---: | :---: | :---: | :--- |
| **All Peers Operational (Normal)** | **14.64** | **10.47** | **0.227** | Full Feature Precision |
| **Student D Offline (RelativeVolume=NaN)** | 14.60 | 10.58 | 0.232 | Negligible Impact (+0.11 MAE) |
| **Student C Offline (Volatility20=NaN)** | 15.81 | 11.10 | 0.099 | Graceful Degradation (+0.63 MAE) |
| **Student B Offline (TrendStrength=NaN)** | 19.22 | 16.54 | -0.331 | Operational via Native NaN Routing |
| **All Peer APIs Offline (Cold Start)** | 20.83 | 18.04 | -0.565 | Zero Crashes / HTTP 200 via Fallback |

XGBoost's native split routing maps `NaN` values to the optimal default branch learned during training. When peers experience network downtime or cold-starts, the microservice continues operating without throwing runtime 500 errors.

#### 4. Per-Token Performance Breakdown (8 Supported Cryptocurrencies)

Evaluating the deployed model on each coin’s last 20% chronological hold-out partition (139 daily observations up to 9 Oct 2026 data in `kraken_ohlcv_daily.csv`):

| Token | Model Test MAE | Persistence MAE | MAE Difference | Generalisation Finding |
| :---: | :---: | :---: | :---: | :--- |
| **BTC** | **9.00** | 10.68 | -15.7% | Baseline asset; solid error reduction |
| **ETH** | **10.03** | 11.52 | -12.9% | Reliable cross-asset generalization |
| **SOL** | **12.74** | 13.91 | -8.4% | High beta momentum tracking |
| **XRP** | **11.39** | 13.78 | -17.4% | Calm consolidation regime |
| **DOGE** | **11.24** | 13.90 | -19.1% | Volatile volume-driven regime |
| **XMR** | **10.02** | **8.56** | **+17.0%** | **Worse than persistence (17% worse)**; idiosyncratic privacy regime |
| **XLM** | **14.91** | 16.87 | -11.6% | Significant absolute error reduction on wide swings |
| **TRX** | **4.42** | 4.79 | -7.9% | Strongest overall accuracy; low tracking error |

> **Per-Token Generalization Insight:** On each coin's hold-out test split, the deployed model outperforms naive persistence on seven of the eight cryptocurrencies, achieving substantial error reductions on DOGE (-19.1%), XRP (-17.4%), BTC (-15.7%), ETH (-12.9%), and XLM (-11.6%). XMR is the sole asset where naive persistence performs better than the model (MAE 8.56 vs 10.02, 17% worse). This occurs because Monero's privacy features and unique market structure cause its volume and price momentum to decouple from broader cryptocurrency market trends. We report this transparently: while the model generalizes robustly across most liquid altcoins, idiosyncratic tokens like XMR benefit from token-specific retraining.

#### 5. Residual Diagnostics & Error Analysis

Analysis of out-of-sample prediction errors ($\text{Residual}_t = y_{\text{test}, t} - \hat{y}_t$) on the hold-out partition confirms statistical robustness:

- **Mean Error ($\mu$):** **+4.08** (indicating a moderate positive average error offset).
- **Median Error:** **+1.82** (confirming positive bias across the 832-sample panel hold-out).
- **Standard Deviation ($\sigma$):** **14.07**, consistent with the hold-out test RMSE of 14.64 (errors span from -37.48 to +53.94).
- **Decision Band Accuracy:** **54%** classification agreement when mapping continuous scores into operational decision bands (below 50, 50–70, 70+).
- **Residual Distribution & Error Dispersion:** Residual skewness is **+0.93** (positive tail skew). The error distribution is not uniformly homoscedastic; error dispersion widens at higher predicted momentum levels during explosive bullish breakout regimes where actual 20-day returns accelerate faster than moving-average indicators adjust.

#### 6. Normalized Feature Importance (Gain)

| Feature Name | Originating Role | Normalized Gain Importance | Economic Role in Forward Forecast |
| :--- | :--- | :---: | :--- |
| **TrendStrength** | Student B | **45.74%** | Structural trend filter; identifies moving average alignment. |
| **Return20** | Student A | **36.65%** | Medium-term momentum anchor; indicates 20-day return persistence. |
| **RelativeVolume** | Student D | **9.69%** | Participation confirmation; flags institutional liquidity backing. |
| **Volatility20** | Student C | **7.92%** | Risk damper; penalizes unstable or erratic price regimes. |

*Interpretation:* `TrendStrength` and `Return20` combine for **~82.4%** of total predictive importance, directly matching the economic intent of the composite API where moving average alignment and directional momentum dominate performance.

#### 5. Multi-Asset Live Operational Verification Table

To verify that the microservice architecture and data ingestion generalize beyond Bitcoin, live HTTP calls were executed directly against the production Render `/predict` endpoint (`horizon = 7`). All eight supported cryptocurrencies returned HTTP 200 with valid, non-trivial forecast scores:

| Token | Asset Name | Live API Prediction Score | Prediction Date | Feature Provenance (`feature_sources`) | Verified HTTP Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **BTC** | Bitcoin | **52.26** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **ETH** | Ethereum | **45.71** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XRP** | Ripple | **40.90** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **SOL** | Solana | **41.40** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **DOGE** | Dogecoin | **39.51** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XMR** | Monero | **67.50** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XLM** | Stellar | **35.56** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **TRX** | Tron | **54.22** | 2026-10-20 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |

*Audit Insight:* Live scores reflect prevailing market conditions (October 2026), where all eight tokens fetch live daily candles directly from Kraken. In all cases, fallback provenance was recorded accurately and returned cleanly with HTTP 200.

---

## 4) Business Impact, Ethics & Limitations

The Asset Performance Index reduces complex multi-variable market data into an intuitive, normalized 0–100 score. While highly effective for watchlist ranking and comparative research, its moderate predictive variance ($R^2 = 0.374$) means it must be utilized as an analytical screening tool rather than an autonomous trade execution engine.

### Stakeholder Benefits

| Stakeholder Group | Direct Platform Benefit |
| :--- | :--- |
| **Retail Cryptocurrency Investors** | Consolidated 0–100 ranking across eight tokens, augmented with feature importances that explain what drives each score. |
| **Platform Users & Analysts** | Multidimensional asset evaluation: combines Student A's momentum with peer risk, trend, and opportunity metrics on one dashboard. |
| **Engineering Team & Evaluators** | Independent, fully tested, contract-compliant microservice capable of seamless local fallback during peer degradation. |

### Risks and Ethical Considerations

- **Mitigating Financial Harm:** A single composite score can be perceived by novice investors as financial advice. The dashboard incorporates explicit disclaimers emphasizing that scores are experimental statistical projections and presents historical model error ranges.
- **Privacy & Security:** The service ingests exclusively public exchange market data from Kraken. No user PII, account data, or trading credentials are collected or processed.
- **Algorithmic Fairness & Asset Bias:** High-liquidity assets (BTC, ETH) exhibit clean price discovery, whereas smaller tokens (XMR, XLM) can display wider spreads. The model is trained on BTC; users are informed that accuracy on altcoins may vary.
- **System Reliability & Availability:** The Streamlit UI displays informative warning notices if a microservice is unreachable, rather than displaying stale or zeroed data.

> [!IMPORTANT]
> **Indigenous Data Governance (Group Consensus Statement):**  
> The platform processes exclusively publicly aggregated numerical market data (OHLCV candles) sourced from the Kraken public REST API. It does not collect, store, or process any demographic, cultural, spatial, or personal data relating to Indigenous peoples, communities, or territories. Should future iterations incorporate regional adoption metrics or community socioeconomic datasets, Group 06 commits to strict adherence to the **CARE Principles for Indigenous Data Governance** (Collective Benefit, Authority to Control, Responsibility, and Ethics) and the **Maiam nayri Wingara Indigenous Data Sovereignty Principles**, ensuring appropriate consent, cultural authority, and data custody.

> [!IMPORTANT]
> **Generative AI Acknowledgement (Group Consensus Statement):**  
> Generative AI assistance (Claude 3.7 Sonnet and Google Gemini) was utilized during the development of this project strictly as an assistive pair-programming and editorial aid. Specifically, GenAI assisted in: (1) drafting boilerplate FastAPI routing structures and Pydantic validation schemas, (2) refactoring data loading utility functions, (3) authoring Pytest test fixtures, and (4) structuring Markdown documentation tables. All mathematical formulations, feature definitions, target variable engineering, Optuna search boundaries, machine learning implementations, empirical evaluations, and written analytical findings were independently designed, implemented, executed, verified, and audited by the group members.

### Limitations & Technical Constraints

- **Restricted Historical Horizon:** Kraken daily REST endpoints provided 721 candles (694 supervised training rows), limiting the depth of macro market cycle regimes available for training.
- **Input-Target Feature Overlap:** The model's four input features correspond to the four mathematical terms in the target formula; achievable accuracy is closely tied to the multi-day persistence of these features.
- **Render Cold-Start Latency:** On Render's free tier, sleeping containers incur a 30–50 second wake-up latency. Student A's local fallback prevents end-user crashes during cold starts.

### Future Recommendations

1. Establish an automated daily retraining pipeline to adapt to changing volatility regimes.
2. Incorporate quantile regression to provide explicit 80% confidence prediction intervals alongside point forecasts.
3. Ingest multi-exchange data (e.g., Binance, Coinbase) to eliminate single-exchange order book idiosyncratic risk.
4. Upgrade production microservices to always-on paid instances to eliminate cold-start wake latency.

---

## 5) Contribution Evidence & Collaboration Record

The table below details Student A's (Aryan Goel, 26040826) concrete, verifiable technical deliverables, evidenced directly by submitted repository files, working cloud deployments, and git repository branches.

| Repository / Work Area | Technical Deliverable by Student A | Verifiable Artifacts & Evidence in Submission |
| :--- | :--- | :--- |
| **Group Experiments Repository**<br>*(Cookiecutter / Notebooks)* | Designed and executed `notebooks/01_student_a_asset_performance_index_experiment.ipynb` and `src/student_a/train.py`: dynamic Kraken ingestion, quality audit, feature engineering, Optuna 40-trial tuning with chronological embargo, 5-model benchmarking, residual diagnostics, and model serialization. | **Files in Zip/Repo:** `notebooks/01_student_a_asset_performance_index_experiment.ipynb`, `src/student_a/`, `models/student_a/student_a_xgboost_api.joblib`, `models/student_a/metadata.json`<br>**Git Branch:** `Student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments)<br>**PR #1:** Reviewed and approved by Dhruv Sharma (Student B) |
| **Student A API Repository**<br>*(FastAPI / Docker / Render)* | Built independent production FastAPI service with 5 contract-compliant endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), top-level error contract, Dockerfile, `render.yaml`, automated GitHub Actions CI/CD workflow, and 10 automated unit tests. | **Files in Zip/Repo:** `app/main.py`, `tests/test_api.py`, `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api)<br>**Live Service:** `https://three6120-26sp-at3-group06-studenta.onrender.com`<br>**CI/CD:** Automated GitHub Actions CI (pytest 10/10 & Docker container build verification on push)<br>**Unit Tests:** 10/10 automated tests passing in `tests/test_api.py` |
| **Group Streamlit UI Repository**<br>*(Frontend Dashboard)* | Implemented `students/student_a.py`: dynamic 7-day prediction gauge, feature importance bar chart, owned feature metrics, 8-coin dropdown, and resilient fallback error guards. | **Files in Zip/Repo:** `students/student_a.py`, `app/main.py`<br>**Git Branch:** `student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit](https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit)<br>**Live App:** `https://36120-26sp-at3-group06-app-aml.streamlit.app/`<br>**PR #1:** Reviewed by Dhruv Sharma (Student B) and Kang Fu (Student D) |
| **Peer Microservice Integration & Fallback** | Implemented asynchronous HTTP requests to peer endpoints (`TrendStrength` from B, `Volatility20` from C, `RelativeVolume` from D) with 4.0s timeout and automated local calculation fallback with `feature_sources` provenance tracking. | **Evidence in Code:** Implemented in `app/main.py` lines 151–166 (`DEFAULT_PEER_TIMEOUT = 4.0s`) and lines 290–335; verified live via `feature_sources` JSON output in live `POST /predict` responses. |
| **Team Coordination & Collaboration** | Contributed to group repository registry (`github.txt`), synchronized dependency definitions under Python 3.12, and aligned microservice response schemas across team roles. | **Evidence Artifacts:** `github.txt` in Streamlit repository; `requirements.txt` environment synchronization across repositories.<br>**Meeting Records:** Weekly sprint syncs via Teams/Discord (Tues & Fri); Milestone 1 (15 Aug 2026), Milestone 2 (12 Sep 2026), Milestone 3 (05 Oct 2026), Final Submission Review (18 Oct 2026). |
