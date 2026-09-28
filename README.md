# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## Student A: Asset Performance Analytics

---

## 👤 Student Profile
- **Student Name:** Aryan Goel
- **Student ID:** 26040826
- **Group:** Group 06
- **Assigned Role:** Student A – Asset Performance Analytics
- **Assigned Target:** Asset Performance Index (API)
- **Task Type:** Numerical Regression (Score range: 0.0 – 100.0)
- **Primary Algorithm:** XGBoost Regressor (`xgboost==3.3.0`)
- **Forecast Horizon:** +7 Days ($t+7$)
- **Optimization Strategy:** Optuna (`optuna==4.9.0`) with 5-Fold `TimeSeriesSplit` Cross-Validation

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

A strict chronological **80/20 train/test split** was employed (139 out-of-sample days, zero data leakage).

| Model Configuration | Test RMSE $\downarrow$ | Test MAE $\downarrow$ | Test $R^2$ $\uparrow$ | Performance Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | 14.7752 | 11.4091 | 0.2874 | Predicts $\hat{y}_{t+7} = \text{API}_t$ (today's score persists) |
| **Default XGBoost** | 15.4184 | 11.6636 | 0.2240 | Overfits high variance crypto data; beaten by naive baseline |
| **Optuna-Tuned XGBoost** | **13.8031** | **10.3357** | **0.3781** | **Beats naive baseline across all metrics ($+31.5\%$ relative $R^2$ gain)** |

### Optuna Search Space & Optimal Hyperparameters
- **Tuning Strategy:** 40 trials, 5-fold temporal cross-validation (`TimeSeriesSplit`).
- **Optimal Hyperparameters:**
  ```json
  {
    "n_estimators": 100,
    "max_depth": 2,
    "learning_rate": 0.03548,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "min_child_weight": 7,
    "reg_alpha": 0.01141,
    "reg_lambda": 0.49629
  }
  ```

### Normalized Feature Importance
1. **`Return20`**: **40.95%**
2. **`TrendStrength`**: **40.39%**
3. **`Volatility20`**: **11.35%**
4. **`RelativeVolume`**: **7.31%**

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
