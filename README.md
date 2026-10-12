# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## Student A: Asset Performance Analytics

---

## 👥 Group 06 Team Profile & Task Allocation
- **Group:** Group 06 (UTS 36120 Spring 2026)
- **Student A:** Aryan Goel (ID: `26040826`) – Asset Performance Analytics (Target: API, XGBoost Regressor)
- **Student B:** [Team Member B] (ID: [Student ID B]) – Market Risk Analytics (Target: MRI, LightGBM Regressor)
- **Student C:** [Team Member C] (ID: [Student ID C]) – Trend Detection Analytics (Target: TC, XGBoost Classifier)
- **Student D:** [Team Member D] (ID: [Student ID D]) – Trading Opportunity Analytics (Target: TOR, LightGBM Classifier)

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

A strict chronological **80/20 train/test split** was employed (555 training days, 139 out-of-sample test days, zero lookahead leakage).

| Model Configuration | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | Empirical Evaluation & Justification |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 14.7752 | 11.4091 | 0.2874 | Predicts $\hat{y}_{t+7} = \text{API}_t$ (today's score persists into the future) |
| **Ridge Regression (L2)** | 13.8742 | **10.1379** | 0.3716 | Strong linear baseline; achieves the lowest MAE across all configurations |
| **Random Forest Regressor** | 13.8146 | 10.3241 | 0.3770 | Robust nonlinear bagging baseline, closely competitive with tuned boosting |
| **Default XGBoost** | 15.4184 | 11.6636 | 0.2240 | Overfits high variance crypto data; beaten by simple persistence baseline |
| **Optuna-Tuned XGBoost (Student A)** | **13.7402** | 10.2591 | **0.3837** | **Best overall RMSE & $R^2$ (+33.5% relative gain vs naive persistence)** |

> **Evaluation Insight:** Optuna-tuned XGBoost achieves the strongest overall performance on RMSE (13.7402) and $R^2$ (0.3837). However, the performance margin over Random Forest and Ridge Regression is relatively tight, with Ridge yielding a slightly lower MAE (10.1379 vs 10.2591). XGBoost is selected as the primary production engine due to its superior variance reduction, native handling of missing values from peer microservices, and fast inference speed.

### Optuna Search Space & Hyperparameter Optimization
To prevent temporal data leakage during hyperparameter selection, tuning was conducted with **40 Optuna trials** using a **5-fold `TimeSeriesSplit` cross-validation** scheme on the training partition.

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
  "n_estimators": 100,
  "max_depth": 2,
  "learning_rate": 0.02427,
  "subsample": 0.6,
  "colsample_bytree": 0.7,
  "min_child_weight": 6,
  "reg_alpha": 0.07146,
  "reg_lambda": 0.15547
}
```

### Normalized Feature Importance
Feature importance derived from the final serialized XGBoost regressor (normalized gain):
1. **`TrendStrength` (Student B):** **41.07%**
2. **`Return20` (Student A):** **38.42%**
3. **`Volatility20` (Student C):** **11.95%**
4. **`RelativeVolume` (Student D):** **8.56%**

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
  "prediction": 58.77,
  "forecast_horizon": 7,
  "prediction_date": "2026-09-28",
  "model_used": "XGBoost Regressor",
  "token": "BTC"
}
```

---

## 🛠 Local Setup & Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Data Ingestion & Model Training Pipeline
```bash
python3 train.py
```
This script dynamically fetches OHLCV candles from Kraken's public API, performs data auditing, calculates features, optimizes hyperparameters via Optuna, and exports the serialized model (`models/student_a_xgboost_api.joblib`) and metadata (`models/metadata.json`).

### 3. Run the Interactive Notebook
```bash
jupyter lab notebooks/01_student_a_api_experiment.ipynb
```

### 4. Run the FastAPI Microservice Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation is accessible at `http://localhost:8000/docs`.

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
