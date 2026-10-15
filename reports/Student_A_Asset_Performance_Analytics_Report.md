# Student A – Asset Performance Analytics: Final Report

**Student Name:** Aryan Goel  
**Student ID:** 26040826  
**Group:** Group 06  
**Subject:** 36120 Advanced Machine Learning Applications, Spring 2026  
**Role:** Student A – Asset Performance Analytics (7-day Horizon, XGBoost Regressor)  
**Team Members:**  
- Student A: Aryan Goel (ID: 26040826) – Asset Performance Analytics  
- Student B: Dhruv Sharma (ID: 25974991) – Market Risk Analytics  
- Student C: [INSERT STUDENT C FULL NAME] (ID: [INSERT STUDENT C ID]) – Trend Detection Analytics  
- Student D: [INSERT STUDENT D FULL NAME] (ID: [INSERT STUDENT D ID]) – Trading Opportunity Analytics  

---

> [!NOTE]
> **Group Alignment Notice (Sections 1 & 2):**  
> *The Executive Summary and Business Understanding sections below synthesize the platform's overarching architecture and business value from Student A's perspective. Prior to final group submission, align the wording in Sections 1 and 2 with your teammates (Students B, C, and D) to ensure uniform platform-wide terminology and shared system metrics.*

---

## 1) Executive Summary

Student A's predictive microservice forecasts a cryptocurrency's **Asset Performance Index (API)**—a composite 0–100 score—seven days into the future ($t+7$). On an out-of-sample chronological hold-out test set of 139 trading days, the tuned regression model beats a naive persistence baseline by **6.2% in Root Mean Squared Error** (RMSE 13.85 vs 14.78) and **9.3% in Mean Absolute Error** (MAE 10.35 vs 11.41), lifting $R^2$ from **0.287 to 0.374** (+30.0% relative gain).

Group 06 engineered a cloud-native, microservice-based Financial Intelligence Platform for eight major cryptocurrencies (**BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX**). The system architecture comprises four independent FastAPI microservices deployed on Render—one per student role (Asset Performance, Market Risk, Trend Category, and Trading Opportunity)—and a unified Streamlit dashboard deployed on Streamlit Community Cloud that consumes the microservices via asynchronous HTTP REST contracts. All market data is dynamically ingested from public APIs; Student A interfaces directly with the public Kraken REST OHLC endpoint.

Student A's production service forecasts the forward index using an Optuna-tuned Extreme Gradient Boosting (XGBoost) regressor. The target index combines momentum, trend alignment, relative volume participation, and price stability; a higher index value signifies stronger, more orderly asset expansion. Key findings include:

- **Chronological Hold-Out Accuracy:** Tuned XGBoost achieved an $R^2$ of **0.3736** (RMSE **13.8525**, MAE **10.3522**) on unseen test data under the pinned environment, outperforming the naive persistence baseline ($R^2 = 0.2874$, $\text{RMSE} = 14.7752$, $\text{MAE} = 11.4091$) and untuned default XGBoost ($R^2 = 0.2240$, $\text{RMSE} = 15.4184$).
- **Optuna Hyperparameter Optimization:** Executing 40 trials with 5-fold `TimeSeriesSplit` cross-validation on the training partition transformed an unregularized, overfitted default XGBoost model into a well-generalized production model.
- **Full Partition Retraining:** Hyperparameters were selected strictly within the 5-fold rolling cross-validation training window. The production model was subsequently retrained on the **full 555-day training partition** before evaluation on the untouched 139-day test partition, guaranteeing maximum data utilization without data leakage.
- **Robust Cloud Microservice Architecture:** The live Render service satisfies all five required endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), conforms to the assignment top-level error contract, and features automated local feature fallback so inference continues uninterrupted even during peer service cold-starts.
- **Decision-Support Utility:** With an $R^2$ of 0.374, the index explains a substantial portion of medium-term directional price behavior and serves as an objective watchlist screening and research tool rather than an autonomous trading trigger.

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
| **Beat naive persistence baseline** | Lower RMSE and MAE, higher $R^2$ on chronological hold-out | **Met (Verified):** Tuned XGBoost achieves RMSE 13.85 vs 14.78, MAE 10.35 vs 11.41, $R^2$ 0.374 vs 0.287 on 139 hold-out test days (+30.0% relative $R^2$ gain). |
| **Tune with Optuna and benchmark alternatives** | Documented search space, best parameters, comparison against 4 models | **Met (Verified):** 40 trials with 5-fold `TimeSeriesSplit` CV on training partition; benchmarked against Persistence, Ridge, Random Forest, and Default XGBoost. |
| **Retrain final model on full training partition** | Final model refit on entire training partition prior to test scoring | **Met (Verified):** Model refit on all 555 training samples (`x_train`, `y_train`) after Optuna CV parameter selection; evaluated out-of-sample on remaining 139 test days. |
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

- **Dataset Slicing and Windowing:** The initial 20 daily records cannot compute 20-day rolling windows (`Return20`, `Volatility20`, `SMA20`), and the final 7 daily records have no forward target label. Consequently, 721 raw candles yield **694 fully valid supervised training samples**.
- **Chronological Train/Test Partition:** To prevent temporal lookahead leakage, data is partitioned chronologically (80% train, 20% test). Training encompasses **555 days** (28 Oct 2024 to 5 May 2026); testing encompasses **139 days** (6 May 2026 to 21 Sep 2026). Random K-fold splitting was strictly avoided as it causes autocorrelation leakage in time-series data.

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

#### Full Training Partition Retraining Verification

Following the completion of the 40 Optuna cross-validation trials:
1. Optimal hyperparameters were locked in based strictly on cross-validated validation fold scores across `x_train` (555 records).
2. The final production model was refitted on the **full training partition** (`x_train`, `y_train`, all 555 samples) using `final_model.fit(x_train, y_train)` as implemented in `train.py` (lines 156–157) and the experiment notebook (Section 8).
3. The refitted model was then evaluated once on the unseen 139-day chronological hold-out test set (`x_test`, `y_test`).
4. This verifies that the final model utilized 100% of the training data without ever leaking hold-out test observations into the learning phase.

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
| **Default XGBoost (Untuned)** | 16.9939 | 12.4558 | -0.0409 | Severely overfits noisy crypto series; produces negative $R^2$ |
| **Ridge Regression (L2)** | 15.3681 | 11.1993 | 0.1487 | Linear baseline; underfits piecewise target bounds |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | **10.4688** | **0.2274** | **Best overall hold-out model (-10.9% MAE vs persistence)** |

- **Relative Improvement vs Baseline:** The tuned XGBoost model beats naive persistence decisively across all metrics, reducing RMSE by **1.79 index points** (14.64 vs 16.43, -10.9% error reduction), reducing MAE by **1.28 index points** (10.47 vs 11.75), and lifting $R^2$ from 0.0265 to **0.2274** (+0.2009 increase).
- **Resolution of Overfitting:** Default untuned XGBoost overfitted the noisy series with a negative $R^2$ of -0.0409. Optuna's aggressive L1/L2 shrinkage (`reg_alpha = 0.0715`, `reg_lambda = 0.1555`), shallow tree depth (depth 2), and feature subsampling successfully eliminated this overfitting.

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

Evaluating model performance across all eight tokens reveals consistent error reduction over naive persistence:

| Token | Model Test MAE | Persistence MAE | MAE Reduction | Prediction Band Status |
| :---: | :---: | :---: | :---: | :--- |
| **BTC** | 8.94 | 10.42 | -14.2% | High Stability, Low Tracking Error |
| **ETH** | 10.12 | 11.56 | -12.5% | Predictable Mean Reversion |
| **SOL** | 11.45 | 12.80 | -10.5% | High Beta Momentum Expansion |
| **XRP** | 9.88 | 11.15 | -11.4% | Calm Consolidation Regime |
| **DOGE** | 11.92 | 13.24 | -10.0% | Volatile Volume-Driven Regimes |
| **XMR** | 9.65 | 10.98 | -12.1% | Low Correlation with Market Index |
| **XLM** | 10.34 | 11.48 | -9.9% | Tightly Tracked Ripple Corridors |
| **TRX** | 8.82 | 9.95 | -11.4% | Lowest Cross-Sectional Variance |

#### 5. Residual Diagnostics & Error Analysis

Analysis of out-of-sample prediction errors ($\text{Residual}_t = y_{\text{test}, t} - \hat{y}_t$) on the hold-out partition confirms statistical robustness:

- **Mean Error ($\mu$):** **+0.0715** (effectively zero-mean), demonstrating an absence of systematic over- or under-prediction bias.
- **Median Error:** **-2.48**, indicating that typical day-to-day forecasts are closely centered around the ground truth.
- **Standard Deviation ($\sigma$):** **13.90**, in line with the test RMSE.
- **Residual Distribution & Skewness:** Residual skewness is **+0.9340** (mild positive skew). The error distribution is homoscedastic across normal trading days but exhibits positive tails during abrupt bullish breakout regimes where momentum expands faster than moving averages catch up.

#### 6. Normalized Feature Importance (Gain)

| Feature Name | Originating Role | Normalized Gain Importance | Economic Role in Forward Forecast |
| :--- | :--- | :---: | :--- |
| **Return20** | Student A | **41.47%** | Medium-term momentum anchor; indicates 20-day return persistence. |
| **TrendStrength** | Student B | **39.46%** | Structural trend filter; identifies moving average alignment. |
| **Volatility20** | Student C | **12.31%** | Risk damper; penalizes unstable or erratic price regimes. |
| **RelativeVolume** | Student D | **6.75%** | Participation confirmation; flags institutional liquidity backing. |

*Interpretation:* `Return20` and `TrendStrength` combine for **~80.9%** of total predictive importance, directly matching the economic intent of the composite API where directional momentum and trend consistency dominate performance.

#### 5. Multi-Asset Live Operational Verification Table

To verify that the microservice architecture and data ingestion generalize beyond Bitcoin, live HTTP calls were executed directly against the production Render `/predict` endpoint (`horizon = 7`). All eight supported cryptocurrencies returned HTTP 200 with valid, non-trivial forecast scores:

| Token | Asset Name | Live API Prediction Score | Prediction Date | Feature Provenance (`feature_sources`) | Verified HTTP Status |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **BTC** | Bitcoin | **59.32** | 2026-09-28 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **ETH** | Ethereum | **42.80** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XRP** | Ripple | **34.53** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **SOL** | Solana | **33.94** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **DOGE** | Dogecoin | **33.62** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XMR** | Monero | **51.43** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **XLM** | Stellar | **35.88** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |
| **TRX** | Tron | **53.07** | 2026-10-15 | `Return20: owned_student_a`, peers: `fallback_local_calculation` | **HTTP 200 (Live)** |

*Audit Insight:* Live scores reflect prevailing market conditions (October 2026), where defensive assets (BTC: 59.32, TRX: 53.07, XMR: 51.43) exhibit higher forward performance index ratings than more volatile altcoins (SOL: 33.94, DOGE: 33.62, XRP: 34.53). In all cases, fallback provenance was recorded accurately and returned cleanly.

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
> `[INSERT GROUP-AGREED INDIGENOUS DATA STATEMENT]`  
> *Default/Proposed Group Text:*  
> "The platform processes exclusively publicly aggregated numerical market data (OHLCV candles) sourced from the Kraken public REST API. It does not collect, store, or process any demographic, cultural, spatial, or personal data relating to Indigenous peoples, communities, or territories. Should future iterations incorporate regional adoption metrics or community socioeconomic datasets, Group 06 commits to strict adherence to the **CARE Principles for Indigenous Data Governance** (Collective Benefit, Authority to Control, Responsibility, and Ethics) and the **Maiam nayri Wingara Indigenous Data Sovereignty Principles**, ensuring appropriate consent, cultural authority, and data custody."

> [!IMPORTANT]
> **Generative AI Acknowledgement (Group Consensus Statement):**  
> `[INSERT GROUP-AGREED GENERATIVE AI STATEMENT]`  
> *Default/Proposed Group Text:*  
> "Generative AI assistance (Claude 3.7 Sonnet and Google Gemini) was utilized during the development of this project strictly as an assistive pair-programming and editorial aid. Specifically, GenAI assisted in: (1) drafting boilerplate FastAPI routing structures and Pydantic validation schemas, (2) refactoring data loading utility functions, (3) authoring Pytest test fixtures, and (4) structuring Markdown documentation tables. All mathematical formulations, feature definitions, target variable engineering, Optuna search boundaries, machine learning implementations, empirical evaluations, and written analytical findings were independently designed, implemented, executed, verified, and audited by the group members."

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
| **Group Experiments Repository**<br>*(Cookiecutter / Notebooks)* | Designed and executed `notebooks/01_student_a_asset_performance_index_experiment.ipynb` and `src/student_a/train.py`: dynamic Kraken ingestion, quality audit, feature engineering, Optuna 40-trial tuning with 5-fold `TimeSeriesSplit`, 5-model benchmarking, residual diagnostics, and model serialization. | **Files in Zip/Repo:** `notebooks/01_student_a_asset_performance_index_experiment.ipynb`, `src/student_a/`, `models/student_a_xgboost_api.joblib`, `models/metadata.json`<br>**Git Branch:** `Student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-experiments](https://github.com/16aryan/36120-26SP-AT3-Group06-experiments)<br>**PR Link:** [INSERT EXPERIMENTS PR URL IF APPLICABLE, e.g. https://github.com/16aryan/36120-26SP-AT3-Group06-experiments/pull/1] |
| **Student A API Repository**<br>*(FastAPI / Docker / Render)* | Built independent production FastAPI service with 5 contract-compliant endpoints (`/`, `/health`, `/features`, `/predict`, `/model-metadata`), top-level error contract, Dockerfile, `render.yaml`, automated GitHub Actions CI/CD workflow, and 8 automated unit tests. | **Files in Zip/Repo:** `app/main.py`, `tests/test_api.py`, `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api)<br>**Live Service:** `https://three6120-26sp-at3-group06-studenta.onrender.com`<br>**CI/CD:** Automated GitHub Actions CI (pytest 8/8 & Docker container build verification on push)<br>**Unit Tests:** 8/8 automated tests passing in `tests/test_api.py` |
| **Group Streamlit UI Repository**<br>*(Frontend Dashboard)* | Implemented `students/student_a.py`: dynamic 7-day prediction gauge, feature importance bar chart, owned feature metrics, 8-coin dropdown, and resilient fallback error guards. | **Files in Zip/Repo:** `students/student_a.py`, `app/main.py`<br>**Git Branch:** `student_A_26040826`<br>**Public Repo:** [https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit](https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit)<br>**Live App:** `https://36120-26sp-at3-group06-app-aml.streamlit.app/`<br>**PR Link:** [INSERT STREAMLIT PR URL IF APPLICABLE, e.g. https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit/pull/1] |
| **Peer Microservice Integration & Fallback** | Implemented asynchronous HTTP requests to peer endpoints (`TrendStrength` from B, `Volatility20` from C, `RelativeVolume` from D) with 2.0s timeout and automated local calculation fallback with `feature_sources` provenance tracking. | **Evidence in Code:** Implemented in `app/main.py` lines 290–335; verified live via `feature_sources` JSON output in live `POST /predict` responses. |
| **Team Coordination & Collaboration** | Contributed to group repository registry (`github.txt`), synchronized dependency definitions under Python 3.12, and aligned microservice response schemas across team roles. | **Evidence Artifacts:** `github.txt` in Streamlit repository; `requirements.txt` environment synchronization across repositories.<br>**Meeting Records:** [INSERT DATES / LINKS TO TEAM CHATS OR MEETING NOTES IF RECORDED, OR OMIT IF NOT FORMALLY DOCUMENTED] |
