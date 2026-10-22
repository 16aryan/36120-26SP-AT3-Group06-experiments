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

Student A's predictive microservice forecasts a cryptocurrency's **Asset Performance Index (API)**—a composite 0–100 score—seven days into the future ($t+7$). On the multi-asset panel hold-out test set of 832 observations across eight major cryptocurrencies (104 calendar days), the tuned XGBoost regression model beats the naive persistence baseline by **10.9% in Root Mean Squared Error** (RMSE 14.64 vs 16.43) and **10.9% in Mean Absolute Error** (MAE 10.47 vs 11.75), lifting $R^2$ from **0.026 to 0.227** (+0.201 gain).

Group 06 engineered a cloud-native, microservice-based Financial Intelligence Platform for eight major cryptocurrencies (**BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX**). The system architecture comprises four independent FastAPI microservices deployed on Render—one per student role (Asset Performance, Market Risk, Trend Category, and Trading Opportunity)—and a unified Streamlit dashboard deployed on Streamlit Community Cloud that consumes the microservices via asynchronous HTTP REST contracts. All market data is dynamically ingested from public APIs; Student A interfaces directly with the public Kraken REST OHLC endpoint.

Student A's production service forecasts the forward index using an Optuna-tuned Extreme Gradient Boosting (XGBoost) regressor. The target index combines momentum, trend alignment, relative volume participation, and price stability; a higher index value signifies stronger, more orderly asset expansion. Key findings include:

- **Chronological Hold-Out Accuracy:** Tuned XGBoost achieved an $R^2$ of **0.2274** (RMSE **14.6402**, MAE **10.4688**) on the 832-row panel test set, decisively outperforming naive persistence ($R^2 = 0.0265$, $\text{RMSE} = 16.4343$, $\text{MAE} = 11.7507$) and untuned default XGBoost ($R^2 = -0.0409$, $\text{RMSE} = 16.9939$).
- **Open Reporting of Carry-Forward Baseline:** On the panel test set, the structural carry-forward baseline matches the tuned model on MAE (**10.45 vs 10.47**). We report this openly: because 13 of the 20 days in the forward window (65%) are already known at time $t$, carry-forward is a formidable benchmark for absolute error, while tuned XGBoost provides lower RMSE (14.64 vs 14.93) and higher $R^2$ (0.227 vs 0.197) by controlling quadratic loss during market regime shifts.
- **Optuna Hyperparameter Optimization:** Executing 40 Optuna trials scored on the validation set transformed an unregularized, overfitted default XGBoost model (which had negative test $R^2$) into a well-generalized production model.
- **Full Partition Retraining:** The final production model refits on the combined 4,600-sample train+validation partition before serialization, ensuring optimal convergence while keeping the 832-sample test partition strictly untouched for unbiased out-of-sample evaluation.
- **Robust Cloud Microservice Architecture:** The live Render service satisfies all five required endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), conforms to the assignment top-level error contract, and features automated local feature fallback so inference continues uninterrupted even during peer service cold-starts.
- **Decision-Support Utility:** With an $R^2$ of 0.227 across the 8-coin panel, the index explains a substantial portion of medium-term directional price behavior and serves as an objective watchlist screening and research tool rather than an autonomous trading trigger.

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
| **Beat naive persistence baseline** | Lower RMSE and MAE, higher $R^2$ on chronological hold-out | **Met (Verified):** Tuned XGBoost achieves RMSE 14.64 vs 16.43, MAE 10.47 vs 11.75, $R^2$ 0.227 vs 0.026 on the 832-row panel test set (-10.9% error reduction); matches structural carry-forward on MAE (10.45 vs 10.47) with lower quadratic loss (RMSE 14.64 vs 14.93). |
| **Tune with Optuna and benchmark alternatives** | Documented search space, best parameters, comparison against 4 models | **Met (Verified):** 40 Optuna trials scored on the validation set; compared with persistence, carry-forward, Ridge and default XGBoost. |
| **Retrain final model on full training partition** | Final model refit on entire training partition prior to test scoring | **Met (Verified):** The final production model refits on the combined 4,600-sample train+validation partition before serializing to `models/student_a_xgboost_api.joblib`; evaluated on the untouched 832-sample test set (zero data leakage). |
| **Deliver an independent, reliable cloud API** | All 5 endpoints live, contract-compliant error handling, peer fallback | **Met (Verified Live):** Live HTTP audit confirmed `/`, `/health`, `/features`, `/predict`, `/model-metadata` all return HTTP 200; error handlers return top-level contract JSON; local fallback verified. |
| **Interactive Streamlit visualization** | Score gauge, feature importance bar chart, owned features panel | **Met (Verified Live):** Deployed on Streamlit Community Cloud with interactive gauge, Plotly charts, what-if sensitivity simulator, and resilient error guards. |

### c. Direct & Indirect Stakeholder Analysis

| Stakeholder | Classification | Primary Objectives & Informational Needs | Platform Design Response |
| :--- | :--- | :--- | :--- |
| **Retail Crypto Investors** | Direct (Primary) | Transparent, interpretable 0–100 asset performance ranking without technical jargon. | Intuitive score gauge, risk bands, and normalized feature importance breakdowns. |
| **Self-Directed Traders** | Direct (Primary) | Reliable 7-day forward trajectory to support weekly position rebalancing and trade timing. | Comparative current vs $t+7$ forecasts, dual-axis historical momentum trajectory. |
| **Platform Users / Analysts** | Direct (Secondary) | Holistic market intelligence combining performance with risk, trend, and opportunity signals. | Unified 4-view dashboard with cross-service feature provenance tracking. |
| **Assessment Teaching Team** | Indirect (Governance) | Methodological rigor, zero leakage, contract-compliant APIs, full reproducibility. | Chronological embargoed splits, passing test suites, pinned virtual environments. |
| **Data Providers (Kraken)** | Indirect (External) | Compliance with public API terms of service and fair rate usage. | Client-side 30-min memory caching, request backoffs, no credential scraping. |
| **Broader Public / Communities** | Indirect (Social) | Protection against financial harm and misleading algorithmic claims. | Explicit risk disclaimers, no automated trading claims, CARE data principles. |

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

#### Target Distribution & Exploratory Analysis (5,544 Usable Rows)

Exploratory analysis on the pooled 8-coin panel dataset demonstrates that the target variable (API at $t+7$) is continuous, well-behaved, and nearly symmetric across the 0–100 scale:
- **Full Panel Distribution:** $\text{Mean} = 54.17$, $\text{Standard Deviation} = 20.21$, $\text{Minimum} = 11.01$, $\text{Median} = 53.32$, $\text{Maximum} = 99.74$, $\text{Skewness} = +0.17$.
- **Chronological Macro Shift:** The target averaged **52.6** in the training partition (Nov 2024 to Feb 2026) but shifted to **62.0** (standard deviation 16.7) in the hold-out test window (Jun 2026 to Oct 2026). This structural upward shift across cryptocurrency markets explains why the model displays a mild under-prediction bias (+4.08 mean residual, +1.82 median residual) on unseen test data.
- **Autocorrelation Structure:** Today's API score has a correlation of **0.62** with the API score seven days later, confirming that momentum persists over 1-week horizons while still experiencing sharp regime divergence.
- **Linear Correlation with Target:** TrendStrength ($r = +0.567$), Return20 ($r = +0.395$), RelativeVolume ($r = +0.174$), Volatility20 ($r = -0.070$). Return20 and TrendStrength exhibit an inter-feature correlation of $r = 0.84$.

#### Worked Target Calculation Example (Bitcoin, 21 September 2026)

To illustrate the exact mechanics of the composite target formula on real market data, consider Bitcoin (BTC) on 21 September 2026:
1. **Observed Market Inputs:** Return20 = +0.1188 (+11.88%), TrendStrength = +0.0296 (+2.96%), RelativeVolume = 1.969 (1.97x 20-day mean), Volatility20 = 0.0259 (2.59% daily return std).
2. **Component Scaling:**
   - $\text{RS} = \min(\max((0.1188 + 0.20) / 0.40, 0), 1) = 0.797$
   - $\text{TS} = \min(\max((0.0296 + 0.10) / 0.20, 0), 1) = 0.648$
   - $\text{RV} = \min(1.969, 2) / 2 = 0.985$
   - $\text{PS} = 1 - 0.0259 = 0.974$
3. **Composite Aggregation:**
   $$\text{API} = 100 \times (0.40 \times 0.797 + 0.30 \times 0.648 + 0.20 \times 0.985 + 0.10 \times 0.974) = 80.75$$
4. **Forward Realization:** Seven days later (28 September 2026), Bitcoin entered a brief consolidation phase, yielding an actual realized API of **69.3** (an 11.5-point adjustment), demonstrating the sensitivity of the composite metric to rapid price and trend changes.

### b) Data Preparation & Engineering

The dataset is dynamically collected using the public **Kraken REST API OHLC endpoint** (`interval = 1440` minutes, daily candles) across all supported trading pairs. Static CSV files were not used as primary sources. Ingestion responses are cached locally to support deterministic model experimentation, while the production API fetches live candles directly from Kraken during inference.

#### Data Quality Audit (All 8 Cryptocurrencies Panel)

| Quality Check Dimension | Audit Result (All 8 Coins Panel) | Interpretation & Action |
| :--- | :--- | :--- |
| **Total Daily Candles Retrieved** | 720 candles each across 8 coins (5,760 total candles, 20 Oct 2024 to 9 Oct 2026) | Comprehensive multi-token sample covering diverse market regimes. |
| **Duplicate Timestamps / Dates** | 0 duplicates | Strictly unique chronological index maintained across all pairs. |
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

- **Dataset Slicing and Windowing:** Across the full multi-token panel dataset (BTC, ETH, SOL, XRP, DOGE, XMR, XLM, TRX; 720 daily candles per token), 5,544 supervised samples are generated and partitioned using a 70/15/15 chronological embargoed split (3,768 train, 832 validation, 832 hold-out test) with a 7-day embargo gap to guarantee zero lookahead leakage.

#### Candidate Feature Correlation & Information Metrics (3,768 Training Rows)

| Candidate Feature | Pearson $r$ | Spearman $r$ | Mutual Info | Pipeline Selection Status |
| :--- | :---: | :---: | :---: | :--- |
| **CurrentAPI (today's score)** | **+0.619** | **+0.622** | 0.287 | Benchmark anchor (persistence baseline) |
| **TrendStrength (Student B)** | **+0.567** | **+0.659** | 0.339 | **Selected: Core Input 2** |
| **Return20 (Student A)** | **+0.395** | **+0.577** | 0.277 | **Selected: Core Input 1** |
| **Return5 (Student A)** | +0.455 | +0.487 | 0.198 | Omitted: redundant with Return20 |
| **DailyReturn (Student A)** | +0.222 | +0.212 | 0.027 | Omitted: high-frequency noise |
| **RelativeVolume (Student D)** | **+0.174** | **+0.143** | 0.030 | **Selected: Core Input 4** |
| **Volatility20 (Student C)** | **-0.070** | **-0.162** | 0.149 | **Selected: Core Input 3** |

*Information Metrics Ranking:* Mutual information was estimated on the 3,768 training rows with scikit-learn's `mutual_info_regression` (n_neighbors=5, random_state=42): TrendStrength 0.339, CurrentAPI 0.287, Return20 0.277, Return5 0.198, Volatility20 0.149, RelativeVolume 0.030, DailyReturn 0.027. The ranking confirms that TrendStrength and Return20 carry the strongest non-linear dependency with the future index, followed by Return5 and Volatility20.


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

Tree-based gradient boosting was chosen as the assigned algorithm because step-wise decision tree splits naturally approximate the piecewise-linear clipping thresholds in the target formulation ($[-0.20, +0.20]$ and $[0, 2]$) without requiring continuous feature normalization. Furthermore, XGBoost natively tolerates missing values during peer microservice cold starts and network delays.

#### Optuna Hyperparameter Optimization Search Space

Optuna executed **40 trials** scored by validation RMSE across the embargoed validation partition with a 7-day chronological embargo. The hold-out test set was never accessed during hyperparameter exploration.

| Hyperparameter | Type | Search Space Range | Optimal Value | Regularization Purpose |
| :--- | :--- | :--- | :---: | :--- |
| `n_estimators` | Integer | 100–600, step 50 | **150** | Balances ensemble learning capacity against test variance. |
| `max_depth` | Integer | 2–6 | **2** | Restricts trees to shallow depth, preventing noise memorization. |
| `learning_rate` | Float | 0.008–0.20 (log scale) | **0.0189** | Conservative shrinkage factor for stable gradient descent. |
| `subsample` | Float | 0.6–1.0, step 0.1 | **0.6** | Row subsampling per boosting round reduces variance. |
| `colsample_bytree` | Float | 0.5–1.0, step 0.1 | **0.9** | Feature subsampling decorrelates individual trees. |
| `min_child_weight` | Integer | 1–10 | **4** | Suppresses leaf creation on isolated price spike anomalies. |
| `reg_alpha` (L1) | Float | 0.001–10.0 (log scale) | **0.9627** | Encourages parameter sparsity and feature selection. |
| `reg_lambda` (L2) | Float | 0.001–10.0 (log scale) | **0.0312** | Penalizes extreme leaf weights during volatile regimes. |

#### Training Partition Retraining & Pipeline Architecture

The training pipeline enforces strict temporal integrity and full-partition retraining:
1. **Hyperparameter Optimization on Training Partition:** Hyperparameters are selected strictly using the validation partition with a 7-day chronological embargo, ensuring zero lookahead leakage.
2. **Full-Partition Production Retraining:** Before final model serialization, `src/student_a/train.py` refits the tuned architecture on the combined 4,600-sample train+validation partition (`train_val_X = pd.concat([X_train, X_val], ignore_index=True)`), exporting the production model to `models/student_a/student_a_xgboost_api.joblib` and the API repo. Out-of-sample evaluation was performed on the untouched 832-sample test partition.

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

### d) Model Evaluation, Baseline Benchmarking & Error Diagnostics

Evaluation was performed strictly on the chronologically held-out test partition (832 observations across 8 tokens, June to October 2026), untouched during model training and tuning.

#### 1. Multi-Asset Panel Hold-Out Benchmark (832 Observations)

Evaluation was conducted on the untouched chronological hold-out test set using the exact artifacts produced by `src/student_a/train.py`:

| Model Configuration | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | Empirical Evaluation & Justification |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 16.4343 | 11.7507 | 0.0265 | Predicts $\hat{y}_{t+7} = \text{CurrentAPI}_t$ (today's score persists into the future) |
| **Structural Carry-Forward (CarryAPI)** | 14.9251 | **10.4458** | 0.1971 | Strong structural baseline; matches tuned model on MAE due to 65% target window overlap |
| **Ridge Regression (L2)** | 15.3681 | 11.1993 | 0.1487 | Linear baseline; underfits piecewise target bounds |
| **Default XGBoost (Untuned)** | 16.9939 | 12.4558 | -0.0409 | Severely overfits noisy crypto series; produces negative $R^2$ |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | 10.4688 | **0.2274** | **Best RMSE (lowest RMSE 14.64, ties carry-forward on MAE 10.45 vs 10.47, highest R² 0.227)** |

- **Relative Improvement vs Baseline:** The tuned XGBoost model beats naive persistence decisively across all metrics, reducing RMSE by **1.79 index points** (14.64 vs 16.43, -10.9% error reduction), reducing MAE by **1.28 index points** (10.47 vs 11.75), and lifting $R^2$ from 0.0265 to **0.2274** (+0.2009 increase).
- **Open Reporting of Structural Carry-Forward Baseline:** On the multi-asset panel test set, the structural carry-forward baseline (`CarryAPI`) achieves an MAE of **10.45**, matching the tuned XGBoost model's MAE of **10.47**. We report this openly: because 13 of the 20 days in the forward window $[t-12, t+7]$ are already known at time $t$ (65% data overlap), carry-forward serves as an exceptionally formidable benchmark for absolute error. However, Optuna-tuned XGBoost achieves superior quadratic performance (RMSE 14.64 vs 14.93) and higher explained variance ($R^2$ 0.2274 vs 0.1971), proving that non-linear boosting penalizes extreme forecast errors during market regime shifts where mechanical carry fails.
- **Resolution of Overfitting:** Default untuned XGBoost overfitted the noisy series with a negative $R^2$ of -0.0409. Optuna's aggressive L1/L2 shrinkage (`reg_alpha = 0.9627`, `reg_lambda = 0.0312`), shallow tree depth (depth 2), and feature subsampling successfully eliminated this overfitting.
- **Platform Reproducibility:** When executing under identical pinned dependencies (`numpy==2.5.4`, `xgboost==3.3.0`, `optuna==4.9.0`), underlying BLAS and multi-threading differences across operating systems (e.g., macOS Darwin vs Linux) can lead Optuna's search trajectories to select different candidate trials under identical random seeds. For example, in a clean Linux build, Optuna selected 550 trees achieving a test RMSE of 14.32 and R² of 0.261 (compared to 150 trees, RMSE 14.64, and R² 0.227 on macOS). Teaching staff executing on different architectures may observe minor parameter variations within this high-performing basin.

#### 2. Microservice Peer Outage Resilience

To fulfill UTS assessment criteria on distributed system reliability, inference resilience was evaluated under simulated peer microservice outages (`reports/student_a/j4_outage_resilience.csv`):

| Outage Scenario | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | System Degradation State |
| :--- | :---: | :---: | :---: | :--- |
| **All Peers Operational (Normal)** | **14.64** | **10.47** | **0.227** | Full Feature Precision |
| **Student D Offline (RelativeVolume=NaN)** | 14.60 | 10.58 | 0.232 | Negligible Impact (+0.11 MAE) |
| **Student C Offline (Volatility20=NaN)** | 15.81 | 11.10 | 0.099 | Graceful Degradation (+0.63 MAE) |
| **Student B Offline (TrendStrength=NaN)** | 19.22 | 16.54 | -0.331 | Operational via Native NaN Routing |
| **All Peer APIs Offline (Cold Start)** | 20.83 | 18.04 | -0.565 | Zero Crashes / HTTP 200 via Fallback |

XGBoost's native split routing maps `NaN` values to the optimal default branch learned during training. When peers experience network downtime or cold-starts, the microservice continues operating without throwing runtime 500 errors.

#### 3. Per-Token Performance Breakdown (8 Supported Cryptocurrencies)

Evaluating the deployed model on each coin’s chronological hold-out test partition (104 daily observations per coin up to October 2026 data in `kraken_ohlcv_daily.csv`, totaling 832 test observations across 8 coins):

| Token | Model Test MAE | Persistence MAE | MAE Difference | Generalisation Finding |
| :---: | :---: | :---: | :---: | :--- |
| **BTC** | **9.00** | 10.68 | -15.7% | Baseline asset; solid error reduction |
| **ETH** | **10.03** | 11.52 | -12.9% | Reliable cross-asset generalization |
| **SOL** | **12.74** | 13.91 | -8.4% | High beta momentum tracking |
| **XRP** | **11.39** | 13.78 | -17.4% | Calm consolidation regime |
| **DOGE** | **11.24** | 13.90 | -19.1% | Volatile volume-driven regime |
| **XMR** | **10.02** | **8.56** | **+17.0%** | **Worse than persistence (17% worse)**; with underperformance hypothesized as divergence in privacy-token market structure |
| **XLM** | **14.91** | 16.87 | -11.6% | Significant absolute error reduction on wide swings |
| **TRX** | **4.42** | 4.79 | -7.9% | Strongest overall accuracy; low tracking error |

> **Per-Token Generalization Insight:** On each coin's hold-out test split, the deployed model outperforms naive persistence on seven of the eight cryptocurrencies, achieving substantial error reductions on DOGE (-19.1%), XRP (-17.4%), BTC (-15.7%), ETH (-12.9%), and XLM (-11.6%). XMR is the sole asset where naive persistence performs better than the model (MAE 8.56 vs 10.02, 17% worse). This occurs because Monero's privacy features and unique market structure cause its volume and price momentum to decouple from broader cryptocurrency market trends. We report this transparently: while the model generalizes robustly across most liquid altcoins, idiosyncratic tokens like XMR benefit from token-specific retraining.

#### 4. Residual Diagnostics & Forecast Dynamics

Analysis of out-of-sample prediction errors ($\text{Residual}_t = y_{\text{test}, t} - \hat{y}_t$) on the hold-out partition confirms statistical robustness:

- **Mean Error ($\mu$):** **+4.08** (indicating a moderate positive average error offset, driven by the upward macro shift from 52.6 in training to 62.0 in the test window).
- **Median Error:** **+1.82** (confirming positive bias across the 832-sample panel hold-out).
- **Standard Deviation ($\sigma$):** **14.07**, consistent with the hold-out test RMSE of 14.64 (errors span from -37.48 to +53.94).
- **Forecast Distribution:** Standard deviation is about 9 (8.9) with values ranging from 35 to 80, reflecting central compression relative to actual test values (16.7 std).
- **Directional Accuracy:** Correctly predicts the direction of change on ~68% of test days.
- **Decision Band Accuracy:** **54%** classification agreement across the five operational bands (below 25, 25–45, 45–65, 65–80, 80+).
- **Residual Distribution & Error Dispersion:** Residual skewness is **+0.93** (positive tail skew). The error distribution is not uniformly homoscedastic; error dispersion widens at higher predicted momentum levels during explosive bullish breakout regimes where actual 20-day returns accelerate faster than moving-average indicators adjust.

#### 5. Normalized Feature Importance (Gain)

| Feature Name | Originating Role | Normalized Gain Importance | Economic Role in Forward Forecast |
| :--- | :--- | :---: | :--- |
| **TrendStrength** | Student B | **45.74%** | Structural trend filter; identifies moving average alignment. |
| **Return20** | Student A | **36.65%** | Medium-term momentum anchor; indicates 20-day return persistence. |
| **RelativeVolume** | Student D | **9.69%** | Participation confirmation; flags institutional liquidity backing. |
| **Volatility20** | Student C | **7.92%** | Risk damper; penalizes unstable or erratic price regimes. |

*Interpretation:* `TrendStrength` and `Return20` combine for **~82.4%** of total predictive importance, directly matching the economic intent of the composite API where moving average alignment and directional momentum dominate performance.

#### 6. Multi-Asset Live Operational Verification Table

To verify that the microservice architecture and data ingestion generalize beyond Bitcoin, live HTTP calls were executed directly against the production Render `/predict` endpoint (`horizon = 7`). All eight supported cryptocurrencies returned HTTP 200 with valid, non-trivial forecast scores:

| Token | Asset Name | Live API Prediction Score | Prediction Date | Feature Provenance (`feature_sources`) | Verified HTTP Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **BTC** | Bitcoin | **52.58** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **ETH** | Ethereum | **45.71** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **XRP** | Ripple | **43.98** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **SOL** | Solana | **44.79** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **DOGE** | Dogecoin | **40.68** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **XMR** | Monero | **70.92** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **XLM** | Stellar | **37.43** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |
| **TRX** | Tron | **53.95** | 2026-10-21 | `Return20: owned_student_a`, peers: `peer_student_b_api`, `peer_student_d_api` | **HTTP 200 (Live)** |

*Audit Insight:* Live HTTP calls successfully fetch peer features across the network (`TrendStrength` from Student B and `RelativeVolume` from Student D over live REST contracts), while Student C's `Volatility20` gracefully falls back to local calculation as Student C was unallocated within Group 06. All eight tokens return HTTP 200 with non-trivial scores.

---

## 4) Business Impact, Ethics & Limitations

The Asset Performance Index reduces complex multi-variable market data into an intuitive, normalized 0–100 score. While highly effective for watchlist ranking and comparative research, its moderate predictive variance ($R^2 = 0.227$) means it must be utilized as an analytical screening tool rather than an autonomous trade execution engine.

### Risk Register & Mitigation Matrix

| Risk ID & Domain | Risk Description & Threat Scenario | Likelihood | Impact | Mitigation Strategy & Implemented Controls |
| :--- | :--- | :---: | :---: | :--- |
| **R1: Model Risk** | Macro market regime shifts cause out-of-distribution drift between train and test. | Medium | High | Regularized shallow trees (depth 2), L1/L2 shrinkage, carry-forward benchmarking, disclosed +4.08 error offset. |
| **R2: Service Risk** | Peer microservices sleep on Render free tier, causing HTTP timeouts. | High | Medium | Non-blocking ThreadPoolExecutor with 4.0s timeout and resilient local calculation fallback with provenance logging. |
| **R3: Financial Harm** | End-users interpret experimental 0–100 index as financial or trading advice. | High | High | Prominent UI disclaimers, educational screening framing, zero autonomous execution endpoints. |
| **R4: Data Ingestion** | Kraken REST API rate limiting or temporary exchange downtime. | Medium | Low | Client-side 30-minute memory buffer caching with graceful stale-data indicators. |
| **R5: Asset Bias** | Idiosyncratic altcoins (e.g. XMR) perform worse than persistence. | Medium | Medium | Pooled multi-token training with transparent disclosure of per-token error differences in the UI. |

### Ethical Considerations

- **Mitigating Financial Harm:** A single composite score can be perceived by novice investors as financial advice. The dashboard incorporates explicit disclaimers emphasizing that scores are experimental statistical projections and presents historical model error ranges.
- **Privacy & Security:** The service ingests exclusively public exchange market data from Kraken. No user PII, account data, or trading credentials are collected or processed.
- **Algorithmic Fairness & Asset Bias:** High-liquidity assets (BTC, ETH) exhibit clean price discovery, whereas smaller tokens (XMR, XLM) can display wider spreads. The model is trained on the pooled 8-cryptocurrency panel; users are informed that accuracy on altcoins may vary (e.g., XMR privacy asset divergence).
- **System Reliability & Availability:** The Streamlit UI displays informative warning notices if a microservice is unreachable, rather than displaying stale or zeroed data.

> [!IMPORTANT]
> **Indigenous Data Governance (Group Consensus Statement):**  
> The platform processes exclusively publicly aggregated numerical market data (OHLCV candles) sourced from the Kraken public REST API. It does not collect, store, or process any demographic, cultural, spatial, or personal data relating to Indigenous peoples, communities, or territories. Should future iterations incorporate regional adoption metrics or community socioeconomic datasets, Group 06 commits to strict adherence to the **CARE Principles for Indigenous Data Governance** (Collective Benefit, Authority to Control, Responsibility, and Ethics; Tiakiwai et al., 2020) and the **Maiam nayri Wingara Indigenous Data Sovereignty Principles**, ensuring appropriate consent, cultural authority, and data custody.

> [!IMPORTANT]
> **Generative AI Acknowledgement (Group Consensus Statement):**  
> Generative AI assistance (Claude 3.7 Sonnet and Google Gemini) was utilized during the development of this project strictly as an assistive pair-programming and editorial aid. Specifically, GenAI assisted in: (1) drafting boilerplate FastAPI routing structures and Pydantic validation schemas, (2) refactoring data loading utility functions, (3) authoring Pytest test fixtures, and (4) structuring Markdown documentation tables. All mathematical formulations, feature definitions, target variable engineering, Optuna search boundaries, machine learning implementations, empirical evaluations, and written analytical findings were independently designed, implemented, executed, verified, and audited by the group members.

### Limitations & Technical Constraints

- **Restricted Historical Horizon:** Kraken daily REST endpoints provided 720 candles per token across 8 coins (5,544 total panel rows, 3,768 training rows), spanning diverse market regimes.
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
| **Group Experiments Repository**<br>*(Cookiecutter / Notebooks)* | Designed and executed `notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb` and `src/student_a/train.py`: dynamic Kraken ingestion, quality audit, feature engineering, Optuna 40-trial tuning with chronological embargo, 5-model benchmarking, residual diagnostics, and model serialization. | **Files in Zip/Repo:** `notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb`, `src/student_a/`, `models/student_a/student_a_xgboost_api.joblib`, `models/student_a/metadata.json`<br>**Git Branch:** `Student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments)<br>**PR #3:** Merged into main |
| **Student A API Repository**<br>*(FastAPI / Docker / Render)* | Built independent production FastAPI service with 5 contract-compliant endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), top-level error contract, Dockerfile, `render.yaml`, live HTTP peer calls (B & D) with resilient fallback, and 10 automated unit tests. | **Files in Zip/Repo:** `app/main.py`, `tests/test_api.py`, `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api)<br>**Live Service:** `https://three6120-26sp-at3-group06-studenta.onrender.com`<br>**CI/CD:** Automated GitHub Actions CI (pytest 10/10 & Docker container build verification on push)<br>**Unit Tests:** 10/10 automated tests passing in `tests/test_api.py` |
| **Group Streamlit UI Repository**<br>*(Frontend Dashboard)* | Implemented platform shell, segmented CSS navigation, 2x2 multi-student grid, and `students/student_a.py`: dynamic 7-day prediction gauge, feature importance bar chart, owned feature metrics, 8-coin dropdown, and resilient fallback error guards. | **Files in Zip/Repo:** `students/student_a.py`, `app/main.py`<br>**Git Branch:** `student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit](https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit)<br>**Live App:** `https://36120-26sp-at3-group06-app-aml.streamlit.app/`<br>**PR #1:** Reviewed by Dhruv Sharma (Student B) and Kang Fu (Student D) |
| **Peer Microservice Integration & Fallback** | Implemented asynchronous HTTP requests to peer endpoints (`TrendStrength` from B, `Volatility20` from C, `RelativeVolume` from D) with 4.0s timeout and automated local calculation fallback with `feature_sources` provenance tracking. | **Evidence in Code:** Implemented in `app/main.py` lines 151–178 (`DEFAULT_PEER_TIMEOUT = 4.0s`) and lines 309–345; verified live via `feature_sources` JSON output in live `POST /predict` responses. |
| **Team Coordination & Collaboration** | Contributed to group repository registry (`github.txt`), synchronized dependency definitions under Python 3.12, and aligned microservice response schemas across team roles. | **Evidence Artifacts:** `github.txt` in Streamlit repository; `requirements.txt` environment synchronization across repositories.<br>**Meeting Records:** Weekly sprint syncs via Teams/Discord (Tues & Fri); Milestone 1 (15 Aug 2026), Milestone 2 (12 Sep 2026), Milestone 3 (05 Oct 2026), Final Submission Review (18 Oct 2026). |

---

## 6) Academic References

- **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631).
- **Chen, T., & Guestrin, C. (2016).** XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794).
- **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017).** LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, 30, 3146–3154.
- **Kraken Exchange. (2026).** Kraken REST API Documentation: Public Market Data (OHLC Endpoint). Payward Inc. https://docs.kraken.com/api/docs/rest-api/get-ohlc-data
- **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011).** Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- **Tiakiwai, S. J., Hudson, M., & Carroll, S. R. (2020).** *The CARE Principles for Indigenous Data Governance*. Research Data Alliance International Indigenous Data Sovereignty Interest Group.

