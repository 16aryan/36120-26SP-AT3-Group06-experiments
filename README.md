# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
## Assessment Task 3: Cryptocurrency Financial Intelligence Platform
### Student A: Asset Performance Analytics (API Microservice & Experimentation)

---

## 👥 Student & Group Information
- **Group Number:** Group 06
- **Student A Name:** Aryan Goel (Student ID: 26040826) - Asset Performance Analytics
- **Student B Name:** [Student B Name] (Student ID: [ID]) - Market Risk Analytics
- **Student C Name:** [Student C Name] (Student ID: [ID]) - Trend Detection Analytics
- **Student D Name:** [Student D Name] (Student ID: [ID]) - Trading Opportunity Analytics
- **Assigned Target (Student A):** Asset Performance Index (API)
- **Model Type:** Regression (XGBoost Regressor)
- **Forecast Horizon:** +7 Days ($t+7$)

---

## 🏗 System Architecture & Role Responsibilities

The overall solution consists of a distributed cloud-native architecture:
1. **Shared Experimentation Repo:** Cookiecutter Data Science structure for EDA, feature engineering, and Optuna tuning.
2. **Four Independent FastAPI Services (Render):** One per student exposing owned features and prediction endpoints.
3. **One Group Streamlit Web Application (Streamlit Community Cloud):** Unified investor dashboard consuming all 4 FastAPI microservices.

### Student Responsibilities Matrix:
| Student | Target Variable | Type | Algorithm | Assigned Engineered Features |
| :--- | :--- | :--- | :--- | :--- |
| **Student A (You)** | **Asset Performance Index (API)** | **Regression** | **XGBoost** | `DailyReturn`, `Return5`, `Return20`, `Momentum` |
| Student B | Market Risk Index (MRI) | Regression | LightGBM | `MA5`, `MA20`, `TrendStrength` |
| Student C | Trend Category (TC) | Multiclass | XGBoost | `Volatility20`, `MaxPrice20`, `MaxDrawdown`, `GapRisk` |
| Student D | Trading Opportunity Rating (TOR) | Multiclass | LightGBM | `SMA20(Volume)`, `RelativeVolume` |

---

## 📐 Mathematical Formulation (Student A)

### 1. Owned Features ($t$):
- **Daily Return:** $\text{DailyReturn}_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}}$
- **5-Day Return:** $\text{Return5}_t = \frac{\text{Close}_t - \text{Close}_{t-5}}{\text{Close}_{t-5}}$
- **20-Day Return:** $\text{Return20}_t = \frac{\text{Close}_t - \text{Close}_{t-20}}{\text{Close}_{t-20}}$
- **Momentum Indicator:** $\text{Momentum}_t = \text{Close}_t - \text{Close}_{t-20}$

### 2. Model Input Features:
Student A's model consumes 4 cross-service features:
- `Return20` (Student A)
- `TrendStrength` (Student B)
- `RelativeVolume` (Student D)
- `Volatility20` (Student C)

### 3. Target Formulation (Horizon: $t+7$):
- $\text{RS} = \min\left(\max\left(\frac{\text{Return20} + 0.20}{0.40}, 0\right), 1\right)$
- $\text{TS} = \min\left(\max\left(\frac{\text{TrendStrength} + 0.10}{0.20}, 0\right), 1\right)$
- $\text{RV} = \frac{\min(\text{RelativeVolume}, 2)}{2}$
- $\text{PS} = 1 - \text{Volatility20}$
- $\text{API}_t = 100 \times (0.40 \cdot \text{RS} + 0.30 \cdot \text{TS} + 0.20 \cdot \text{RV} + 0.10 \cdot \text{PS})$
- **Target Variable:** $\text{Target}_t = \text{API}_{t+7}$ *(Historical features at $t$ forecast API at $t+7$)*

---

## 🚀 Setup & Execution Guide

### 1. Environment Installation
Ensure Python 3.12 is active, then install the pinned requirements:
```bash
pip install -r requirements.txt
```

### 2. Data Ingestion & Model Training
Execute the end-to-end training and Optuna hyperparameter optimization pipeline:
```bash
python3 train.py
```
This script will:
1. Dynamically query Kraken's public REST API for daily OHLCV candles (caching a snapshot in `data/`).
2. Verify data quality (zero gaps, zero duplicates, non-zero volume).
3. Compute features and shift target $+7$ days.
4. Execute an 80/20 chronological time-series split.
5. Evaluate a naive persistence baseline against default XGBoost.
6. Run 40 Optuna optimization trials with 5-fold `TimeSeriesSplit`.
7. Evaluate the optimal model on held-out test data.
8. Serialize the model to `models/student_a_xgboost_api.joblib` and metadata to `models/metadata.json`.

### 3. Running the Jupyter Experimentation Notebook
Launch JupyterLab to interact with the visual analysis and diagnostic plots:
```bash
jupyter lab notebooks/01_student_a_api_experiment.ipynb
```

---

## 🌐 FastAPI Microservice Execution

Launch the Student A FastAPI service locally:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive API documentation will be available at: `http://localhost:8000/docs`

### Tested Endpoints:
1. `GET /`: Self-documenting API metadata and endpoints.
2. `GET /health`: Health status probe (`{"status": "healthy"}`).
3. `POST /features`: Exposes Student A's owned features (`DailyReturn`, `Return5`, `Return20`, `Momentum`).
4. `POST /predict`: Generates 7-day API forecasts (`{"token": "BTC", "forecast_horizon": 7}`).
5. `GET /model-metadata`: Exposes model algorithm, feature list, and normalized feature importances.

---

## ☁ Deployment Instructions (Render)

1. Push your repository to GitHub.
2. On Render Dashboard:
   - Click **New +** -> **Web Service**.
   - Connect your GitHub repository.
   - Set **Runtime**: `Python 3`.
   - Set **Build Command**: `pip install -r requirements.txt`.
   - Set **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
   - Set **Health Check Path**: `/health`.
3. Click **Deploy Web Service**.

---

## 👥 GitHub Administrator Access Requirements
Teaching staff accounts requiring administrator access:
- `anthony.so@uts.edu.au`
- `reasmey.tith@uts.edu.au`
- `nino.eclarin@uts.edu.au`
- `savinay.singh@uts.edu.au`
- `thehai.bui@uts.edu.au`
- `siddharth.arora@uts.edu.au`
- `sidhant.bajaj@uts.edu.au`
- `yasi.mohammadi@uts.edu.au`
- `tyler.htun@uts.edu.au`
