#!/usr/bin/env python3
"""
Script to generate the complete, professional Word document (.docx)
for Student A (Aryan Goel - 26040826): Asset Performance Analytics.
UTS 36120 Advanced Machine Learning Applications, Spring 2026.
HD standard: Worked example, exploratory analysis with macro shift,
stakeholder matrix, risk register, and APA academic references.
"""

from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

def create_report():
    doc = Document()

    # 1 inch margins
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Style colors
    PRIMARY = RGBColor(15, 23, 42)      # Slate 900
    NAVY = RGBColor(30, 58, 138)         # Navy 900
    MUTED = RGBColor(100, 116, 139)     # Slate 500
    BODY = RGBColor(51, 65, 85)         # Slate 700
    HIGHLIGHT = RGBColor(180, 83, 9)    # Amber 700

    def set_cell_background(cell, fill_hex):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
        tcPr.append(shd)

    def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
        tcPr = cell._tc.get_or_add_tcPr()
        tcMar = parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            f'</w:tcMar>'
        )
        tcPr.append(tcMar)

    def format_table(table, col_widths, headers, data, alt_shading=True):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        
        # Header Row
        hdr_cells = table.rows[0].cells
        for i, title in enumerate(headers):
            hdr_cells[i].text = title
            set_cell_background(hdr_cells[i], "1E3A8A") # Navy
            set_cell_margins(hdr_cells[i], top=120, bottom=120, left=150, right=150)
            p = hdr_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.name = "Calibri"
                run.font.size = Pt(9.5)
        
        # Data Rows
        for r_idx, row_data in enumerate(data):
            row_cells = table.add_row().cells
            bg_color = "F8FAFC" if (r_idx % 2 == 1 and alt_shading) else "FFFFFF"
            for c_idx, cell_value in enumerate(row_data):
                row_cells[c_idx].text = cell_value
                set_cell_background(row_cells[c_idx], bg_color)
                set_cell_margins(row_cells[c_idx], top=100, bottom=100, left=150, right=150)
                p = row_cells[c_idx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.color.rgb = BODY
                    run.font.name = "Calibri"
                    run.font.size = Pt(9)
        
        # Set Widths
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                row.cells[idx].width = Inches(width)

    def add_p(text, style='Normal', space_after=6, bold=False, color=BODY, size=10.5):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        run.bold = bold
        run.font.name = "Calibri"
        run.font.size = Pt(size)
        run.font.color.rgb = color
        return p

    def add_callout(title, text):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.25)
        r1 = p.add_run(f"[{title}] ")
        r1.bold = True
        r1.font.name = "Calibri"
        r1.font.size = Pt(10)
        r1.font.color.rgb = HIGHLIGHT
        r2 = p.add_run(text)
        r2.font.name = "Calibri"
        r2.font.size = Pt(10)
        r2.font.italic = True
        r2.font.color.rgb = BODY
        return p

    def add_bullet(bold_prefix, text):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        r_bold = p.add_run(bold_prefix)
        r_bold.bold = True
        r_bold.font.name = "Calibri"
        r_bold.font.size = Pt(10)
        r_bold.font.color.rgb = PRIMARY
        r_text = p.add_run(text)
        r_text.font.name = "Calibri"
        r_text.font.size = Pt(10)
        r_text.font.color.rgb = BODY
        return p

    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(16)
        run.font.color.rgb = NAVY
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(13)
        run.font.color.rgb = PRIMARY
        return p

    def add_h3(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(11)
        run.font.color.rgb = NAVY
        return p

    # ==================== TITLE & HEADER ====================
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run("Student A – Asset Performance Analytics:\nFinal Report")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(22)
    r_title.font.color.rgb = PRIMARY

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_after = Pt(10)
    r_meta = p_meta.add_run("Aryan Goel  ·  Student ID: 26040826  ·  Group 06  ·  36120 Advanced Machine Learning Applications, Spring 2026\n"
                           "Team Profile: Student A: Aryan Goel (26040826) | Student B: Dhruv Sharma (25974991) | Student C: Unallocated (Group Maintained) | Student D: Kang Fu (24998534)")
    r_meta.font.name = "Calibri"
    r_meta.font.size = Pt(9.5)
    r_meta.font.color.rgb = MUTED

    add_callout("GROUP ALIGNMENT NOTICE", "The Executive Summary and Business Understanding sections below are synthesized from Student A's perspective. Align wording with your teammates (Students B, C, D) prior to final group submission.")

    # ==================== 1. EXECUTIVE SUMMARY ====================
    add_h1("1) Executive Summary")
    add_p("Student A's predictive microservice forecasts a cryptocurrency's Asset Performance Index (API)—a composite 0–100 score—seven days into the future (t+7). On the multi-asset panel hold-out test set of 832 observations across eight major cryptocurrencies (104 calendar days), the tuned XGBoost regression model beats the naive persistence baseline by 10.9% in Root Mean Squared Error (RMSE 14.64 vs 16.43) and 10.9% in Mean Absolute Error (MAE 10.47 vs 11.75), lifting R² from 0.026 to 0.227 (+0.201 gain).")
    
    add_p("Group 06 engineered a cloud-native, microservice-based Financial Intelligence Platform for eight major cryptocurrencies (BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX). The system architecture comprises four independent FastAPI microservices deployed on Render—one per student role (Asset Performance, Market Risk, Trend Category, and Trading Opportunity)—and a unified Streamlit dashboard deployed on Streamlit Community Cloud that consumes the microservices via asynchronous HTTP REST contracts. All market data is dynamically ingested from public APIs; Student A interfaces directly with the public Kraken REST OHLC endpoint.")

    add_p("Student A's production service forecasts the forward index using an Optuna-tuned Extreme Gradient Boosting (XGBoost) regressor (Chen & Guestrin, 2016). The target index combines momentum, trend alignment, relative volume participation, and price stability; a higher index value signifies stronger, more orderly asset expansion. Key findings include:")

    add_bullet("Chronological Hold-Out Accuracy: ", "Tuned XGBoost achieved an R² of 0.2274 (RMSE 14.6402, MAE 10.4688) on the 832-row panel test set, decisively outperforming naive persistence (R² = 0.0265, RMSE = 16.4343, MAE = 11.7507) and untuned default XGBoost (R² = -0.0409, RMSE = 16.9939).")
    add_bullet("Open Reporting of Carry-Forward Baseline: ", "On the panel test set, the structural carry-forward baseline matches the tuned model on MAE (10.45 vs 10.47). We report this openly: because 13 of the 20 days in the forward window (65%) are already known at time t, carry-forward is a formidable benchmark for absolute error, while tuned XGBoost provides lower RMSE (14.64 vs 14.93) and higher R² (0.227 vs 0.197) by controlling quadratic loss during market regime shifts.")
    add_bullet("Optuna Hyperparameter Optimization: ", "Executing 40 Optuna trials scored on the validation set transformed an unregularized, overfitted default XGBoost model (which had negative test R²) into a well-generalized production model.")
    add_bullet("Full Partition Retraining: ", "The final production model refits on the combined 4,600-sample train+validation partition before serialization, ensuring optimal convergence while keeping the 832-sample test partition strictly untouched for unbiased out-of-sample evaluation.")
    add_bullet("Robust Cloud Microservice Architecture: ", "The live Render service satisfies all five required endpoints (/ , /health , /features , /predict , /model-metadata), conforms to the assignment top-level error contract, and features live HTTP calls to peer services with automated local feature fallback so inference continues uninterrupted even during peer cold-starts.")
    add_bullet("Decision-Support Utility: ", "With an R² of 0.227 across the 8-coin panel, the index explains a substantial share of medium-term directional price behavior and serves as an objective watchlist screening and research tool rather than an autonomous trading trigger.")

    # ==================== 2. BUSINESS UNDERSTANDING ====================
    add_h1("2) Business Understanding")
    add_p("Cryptocurrency markets operate continuously across 24/7 global exchanges and are characterized by heavy volatility, non-stationary regimes, and noisy price signals. Investors, analysts, and trading desks require an objective, normalized metric to quickly compare multi-asset momentum and stability before allocating capital or performing fundamental audits. Student A's Asset Performance Index provides this capability by evaluating how strong an asset's multi-factor momentum and structure will be one week ahead.")

    add_h2("a. Business Use Cases")
    table_uc = doc.add_table(rows=1, cols=3)
    format_table(
        table_uc,
        [1.8, 1.4, 3.3],
        ["Use Case", "Target User", "How the Asset Performance Index Helps"],
        [
            ["Watchlist Screening", "Retail Investor", "Ranks the eight supported cryptocurrencies by 7-day forecast score, allowing investors to prioritize high-potential assets for in-depth research."],
            ["Weekly Portfolio Review", "Self-Directed Trader", "Compares current API scores against 7-day forward predictions to identify assets expected to strengthen, stall, or face momentum exhaustion."],
            ["Multi-Perspective Decision Support", "Platform Users", "Evaluates performance alongside peer analytics (Market Risk, Trend Category, Trading Opportunity) for a holistic assessment of signal quality."],
            ["Explainability & Market Research", "Analyst / Student", "Inspects global feature importances and historical feature contributions to understand the exact drivers of projected momentum."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h2("b. Key Objectives & Verification Status")
    table_obj = doc.add_table(rows=1, cols=3)
    format_table(
        table_obj,
        [2.0, 2.0, 2.5],
        ["Objective", "Measure of Success", "Status & Quantitative Verification"],
        [
            ["Forecast 7 days ahead across all 8 tokens", "Valid continuous score (0–100) returned for all supported coins", "Met (Verified Live): /predict accepts BTC, ETH, XRP, SOL, DOGE, XMR, XLM, TRX with horizon fixed at 7 days. Verified live on Render across all 8 tokens."],
            ["Beat naive persistence baseline", "Lower RMSE and MAE, higher R² on chronological hold-out", "Met (Verified): Tuned XGBoost achieves RMSE 14.64 vs 16.43, MAE 10.47 vs 11.75, R² 0.227 vs 0.026 on the 832-row panel test set (-10.9% error reduction); matches structural carry-forward on MAE (10.45 vs 10.47) with lower quadratic loss (RMSE 14.64 vs 14.93)."],
            ["Tune with Optuna and benchmark alternatives", "Documented search space, best parameters, comparison against 4 models", "Met (Verified): 40 Optuna trials scored on the validation set; compared with persistence, carry-forward, Ridge and default XGBoost."],
            ["Retrain final model on full training partition", "Final model refit on entire training partition prior to test scoring", "Met (Verified): The final production model refits on the combined 4,600-sample train+val partition before serializing to models/student_a_xgboost_api.joblib; evaluated on the untouched 832-sample test set (zero data leakage)."],
            ["Deliver an independent, reliable cloud API", "All 5 endpoints live, contract-compliant error handling, peer fallback", "Met (Verified Live): Live HTTP audit confirmed all 5 endpoints return HTTP 200; error handlers return top-level contract JSON; local fallback verified."],
            ["Interactive Streamlit visualization", "Score gauge, feature importance bar chart, owned features panel", "Met (Verified Live): Deployed on Streamlit Cloud with dynamic gauge, Plotly charts, simulator, and error guards."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # Direct and Indirect Stakeholder Analysis Table (HD Upgrade)
    add_h2("c. Direct & Indirect Stakeholder Analysis")
    table_stk_analysis = doc.add_table(rows=1, cols=4)
    format_table(
        table_stk_analysis,
        [1.5, 1.1, 2.0, 1.9],
        ["Stakeholder", "Classification", "Primary Objectives & Informational Needs", "Platform Design Response"],
        [
            ["Retail Crypto Investors", "Direct (Primary)", "Transparent, interpretable 0–100 asset performance ranking without technical jargon.", "Intuitive score gauge, risk bands, and normalized feature importance breakdowns."],
            ["Self-Directed Traders", "Direct (Primary)", "Reliable 7-day forward trajectory to support weekly position rebalancing and trade timing.", "Comparative current vs t+7 forecasts, dual-axis historical momentum trajectory."],
            ["Platform Users / Analysts", "Direct (Secondary)", "Holistic market intelligence combining performance with risk, trend, and opportunity signals.", "Unified 4-view dashboard with cross-service feature provenance tracking."],
            ["Assessment Teaching Team", "Indirect (Governance)", "Methodological rigor, zero leakage, contract-compliant APIs, full reproducibility.", "Chronological embargoed splits, passing test suites, pinned virtual environments."],
            ["Data Providers (Kraken)", "Indirect (External)", "Compliance with public API terms of service and fair rate usage.", "Client-side 30-min memory caching, request backoffs, no credential scraping."],
            ["Broader Public / Communities", "Indirect (Social)", "Protection against financial harm and misleading algorithmic claims.", "Explicit risk disclaimers, no automated trading claims, CARE data principles."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # ==================== 3. STUDENT A: ASSET PERFORMANCE ANALYTICS ====================
    add_h1("3) Student A: Asset Performance Analytics")
    add_p("Aryan Goel  ·  Student ID: 26040826  ·  Group 06  ·  Assigned Model: XGBoost Regressor  ·  Horizon: 7 Days", bold=True, color=NAVY)

    add_h2("a) Target Variable Formulation")
    add_p("The target variable is the Asset Performance Index (API) evaluated seven days after the observation date (t+7). The API is a continuous composite metric bounded between 0 and 100, designed such that higher values represent robust price momentum, strong trend direction, elevated market volume participation, and calm volatility. It synthesizes four underlying indicators:")

    table_target = doc.add_table(rows=1, cols=4)
    format_table(
        table_target,
        [1.8, 2.0, 0.7, 2.0],
        ["Component", "Scaling Formula", "Weight", "Economic Meaning"],
        [
            ["Return Strength (RS)", "min(max((Return20 + 0.20) / 0.40, 0), 1)", "0.40", "20-day momentum, clipped between -20% and +20%."],
            ["Trend Strength Score (TS)", "min(max((TrendStrength + 0.10) / 0.20, 0), 1)", "0.30", "Alignment of 5-day MA relative to 20-day MA (-10% to +10%)."],
            ["Relative Volume Score (RV)", "min(RelativeVolume, 2) / 2", "0.20", "Current volume relative to 20-day moving average (0x to 2x)."],
            ["Price Stability (PS)", "1 - Volatility20", "0.10", "Lower 20-day return volatility produces higher stability scores."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_p("Composite Target Equation:\nAPI = 100 × (0.40 · RS + 0.30 · TS + 0.20 · RV + 0.10 · PS)", bold=True, color=NAVY)
    add_p("Label Definition for Supervised Learning:\nTarget_t = API.shift(-7)   [Features at day t predict API at day t+7]", bold=True, color=PRIMARY)
    add_p("Formulating the target with a forward shift prevents data leakage. The final seven days of historical data possess features at time t but lack future ground truth labels at t+7; these rows are strictly excluded from the training set and reserved for live operational inference.")

    # Target Distribution & Exploratory Analysis (HD Upgrade)
    add_h3("Target Distribution & Exploratory Analysis (5,544 Usable Rows)")
    add_p("Exploratory analysis on the pooled 8-coin panel dataset demonstrates that the target variable (API at t+7) is continuous, well-behaved, and nearly symmetric across the 0–100 scale:\n"
          "• Full Panel Distribution: Mean = 54.17, Standard Deviation = 20.21, Minimum = 11.01, Median = 53.32, Maximum = 99.74, Skewness = +0.17.\n"
          "• Chronological Macro Shift: The target averaged 52.6 in the training partition (Nov 2024 to Feb 2026) but shifted to 62.0 (standard deviation 16.7) in the hold-out test window (Jun 2026 to Oct 2026). This structural upward shift across cryptocurrency markets explains why the model displays a mild under-prediction bias (+4.08 mean residual, +1.82 median residual) on unseen test data.\n"
          "• Autocorrelation Structure: Today's API score has a correlation of 0.62 with the API score seven days later, confirming that momentum persists over 1-week horizons while still experiencing sharp regime divergence.\n"
          "• Linear Correlation with Target: TrendStrength (r = +0.567), Return20 (r = +0.395), RelativeVolume (r = +0.174), Volatility20 (r = -0.070). Return20 and TrendStrength exhibit an inter-feature correlation of r = 0.84.")

    # Worked Target Example (HD Upgrade)
    add_h3("Worked Target Calculation Example (Bitcoin, 21 September 2026)")
    add_p("To illustrate the exact mechanics of the composite target formula on real market data, consider Bitcoin (BTC) on 21 September 2026:\n"
          "1. Observed Market Inputs: Return20 = +0.1188 (+11.88%), TrendStrength = +0.0296 (+2.96%), RelativeVolume = 1.969 (1.97x 20-day mean), Volatility20 = 0.0259 (2.59% daily return std).\n"
          "2. Component Scaling: RS = min(max((0.1188 + 0.20) / 0.40, 0), 1) = 0.797; TS = min(max((0.0296 + 0.10) / 0.20, 0), 1) = 0.648; RV = min(1.969, 2) / 2 = 0.985; PS = 1 - 0.0259 = 0.974.\n"
          "3. Composite Aggregation: API = 100 × (0.40 × 0.797 + 0.30 × 0.648 + 0.20 × 0.985 + 0.10 × 0.974) = 80.75.\n"
          "4. Forward Realization: Seven days later (28 September 2026), Bitcoin entered a brief consolidation phase, yielding an actual realized API of 69.3 (an 11.5-point adjustment), demonstrating the sensitivity of the composite metric to rapid price and trend changes.")

    add_h2("b) Data Preparation & Engineering")
    add_p("The dataset is dynamically collected using the public Kraken REST API OHLC endpoint (interval = 1440 minutes, daily candles) across all supported trading pairs. In accordance with the assessment brief, static CSV files were not used as primary sources. Responses are cached locally to support deterministic model experimentation, while the production API fetches live candles directly from Kraken during inference.")

    add_h3("Data Quality Audit (All 8 Cryptocurrencies Panel)")
    table_audit = doc.add_table(rows=1, cols=2)
    format_table(
        table_audit,
        [3.5, 3.0],
        ["Quality Check Dimension", "Audit Result (All 8 Coins Panel)"],
        [
            ["Total Daily Candles Retrieved", "720 candles each across 8 coins (5,760 total candles, 20 Oct 2024 to 9 Oct 2026)"],
            ["Duplicate Timestamps / Dates", "0 (Strictly unique chronological index)"],
            ["Temporal Gaps in Series", "0 (Continuous daily cadence confirmed)"],
            ["Missing OHLCV Values", "0 null or NaN records"],
            ["Zero or Negative Volume Entries", "0 anomalous volume records"]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Feature Ownership & Dependency Architecture")
    table_feat = doc.add_table(rows=1, cols=4)
    format_table(
        table_feat,
        [1.8, 2.5, 1.2, 1.0],
        ["Feature Name", "Mathematical Definition", "Ownership", "Used in Model?"],
        [
            ["DailyReturn", "(Close_t - Close_t-1) / Close_t-1", "Student A", "No"],
            ["Return5", "(Close_t - Close_t-5) / Close_t-5", "Student A", "No"],
            ["Return20", "(Close_t - Close_t-20) / Close_t-20", "Student A", "Yes (Input 1)"],
            ["Momentum", "Close_t - Close_t-20", "Student A", "No"],
            ["TrendStrength", "(SMA_5 / SMA_20) - 1", "Student B", "Yes (Input 2)"],
            ["Volatility20", "20-day rolling std of DailyReturn", "Student C", "Yes (Input 3)"],
            ["RelativeVolume", "Volume_t / 20-day rolling mean volume", "Student D", "Yes (Input 4)"]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # Candidate Feature Table (HD Upgrade)
    add_h3("Candidate Feature Correlation & Information Metrics (3,768 Training Rows)")
    table_cand = doc.add_table(rows=1, cols=5)
    format_table(
        table_cand,
        [1.8, 1.2, 1.2, 1.1, 1.5],
        ["Candidate Feature", "Pearson r", "Spearman r", "Mutual Info", "Pipeline Selection Status"],
        [
            ["CurrentAPI (today's score)", "+0.619", "+0.622", "0.287", "Benchmark anchor (persistence)"],
            ["TrendStrength (Student B)", "+0.567", "+0.659", "0.339", "Selected: Core Input 2"],
            ["Return20 (Student A)", "+0.395", "+0.577", "0.277", "Selected: Core Input 1"],
            ["Return5 (Student A)", "+0.455", "+0.487", "0.198", "Omitted: redundant with Return20"],
            ["DailyReturn (Student A)", "+0.222", "+0.212", "0.027", "Omitted: high-frequency noise"],
            ["RelativeVolume (Student D)", "+0.174", "+0.143", "0.030", "Selected: Core Input 4"],
            ["Volatility20 (Student C)", "-0.070", "-0.162", "0.149", "Selected: Core Input 3"]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    add_p("Mutual information was estimated on the 3,768 training rows with scikit-learn's mutual_info_regression (n_neighbors=5, random_state=42): TrendStrength 0.339, CurrentAPI 0.287, Return20 0.277, Return5 0.198, Volatility20 0.149, RelativeVolume 0.030, DailyReturn 0.027. The ranking confirms that TrendStrength and Return20 carry the strongest non-linear dependency with the future index, followed by Return5 and Volatility20.")
    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_bullet("Dataset Slicing and Windowing: ", "Across the full multi-token panel dataset (BTC, ETH, SOL, XRP, DOGE, XMR, XLM, TRX; 720 daily candles per token), 5,544 supervised samples are generated.")
    add_bullet("Chronological Train/Val/Test Partition: ", "To prevent temporal lookahead leakage, data is partitioned chronologically (70% train, 15% validation, 15% test) with a 7-day embargo gap. Training encompasses 3,768 rows, validation encompasses 832 rows, and out-of-sample testing encompasses 832 rows (104 days across 8 coins).")

    add_h2("c) Modeling & Hyperparameter Optimization")
    add_p("The assigned algorithm is an Optuna-tuned XGBoost Regressor with shallow trees (depth 2), regularized learning rate, and L1/L2 shrinkage penalties. Tree-based gradient boosting was selected because step-wise decision tree splits naturally approximate the piecewise-linear clipping thresholds in the target formulation without requiring continuous feature normalization, and XGBoost provides native resilience to missing values during peer microservice cold starts.")

    add_h3("Optuna Hyperparameter Optimization Search Space")
    table_optuna = doc.add_table(rows=1, cols=4)
    format_table(
        table_optuna,
        [1.8, 1.8, 1.1, 1.8],
        ["Hyperparameter", "Search Space Range", "Optimal Value", "Regularization Purpose"],
        [
            ["n_estimators", "100–600, step 50", "150", "Balances ensemble learning capacity against test variance."],
            ["max_depth", "2–6", "2", "Restricts trees to shallow depth to eliminate memorization of noise."],
            ["learning_rate", "0.008–0.20 (log scale)", "0.0189", "Conservative shrinkage factor for stable gradient descent."],
            ["subsample", "0.6–1.0, step 0.1", "0.6", "Row subsampling reduces ensemble variance."],
            ["colsample_bytree", "0.5–1.0, step 0.1", "0.9", "Feature subsampling decorrelates individual trees."],
            ["min_child_weight", "1–10", "4", "Suppresses splits on isolated outlier price spikes."],
            ["reg_alpha (L1)", "0.001–10.0 (log scale)", "0.9627", "Encourages parameter sparsity."],
            ["reg_lambda (L2)", "0.001–10.0 (log scale)", "0.0312", "Penalizes extreme leaf weights on volatile days."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Training Partition Retraining & Pipeline Architecture")
    add_p("Across the pooled 8-coin panel dataset (5,544 rows), the production model refits on the combined 4,600-sample train+validation partition in src/student_a/train.py lines 247–250 (train_val_X = pd.concat([X_train, X_val], ignore_index=True), fit_xgboost(train_val_X, train_val_y)) before serializing to models/student_a/student_a_xgboost_api.joblib and copying to the API service repository. The 832-sample test partition was evaluated strictly prior to final production export to ensure zero lookahead data leakage.")

    add_h2("d) Evaluation & Baseline Benchmarking")
    add_p("Evaluation was performed strictly on the chronologically held-out test partition (832 observations across 8 tokens, June to October 2026), untouched during model training and tuning.")

    add_h3("Multi-Asset Panel Hold-Out Benchmark (832 Observations)")
    table_bench = doc.add_table(rows=1, cols=5)
    format_table(
        table_bench,
        [1.8, 1.0, 1.0, 1.0, 2.0],
        ["Model Configuration", "RMSE", "MAE", "R²", "Evaluation Finding"],
        [
            ["Naive Persistence Baseline", "16.4343", "11.7507", "0.0265", "Carries current API score forward as t+7 prediction."],
            ["Structural Carry-Forward", "14.9251", "10.4458", "0.1971", "Strong structural baseline; matches tuned model on MAE due to 65% overlap."],
            ["Ridge Regression (L2)", "15.3681", "11.1993", "0.1487", "Underfits piecewise linear boundaries."],
            ["Default XGBoost (Untuned)", "16.9939", "12.4558", "-0.0409", "Severe overfitting on financial noise; negative R²."],
            ["Optuna-Tuned XGBoost", "14.6402", "10.4688", "0.2274", "Best overall RMSE (14.64), MAE 10.47, highest R² (0.227)."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Peer Microservice Outage Resilience Matrix")
    table_outage = doc.add_table(rows=1, cols=5)
    format_table(
        table_outage,
        [2.0, 1.0, 1.0, 1.0, 2.0],
        ["Peer Outage Scenario", "Test RMSE", "Test MAE", "Test R²", "System Resilience Assessment"],
        [
            ["All Peers Operational (Normal)", "14.64", "10.47", "0.227", "Full feature fidelity."],
            ["Student D Offline (RelativeVolume=NaN)", "14.60", "10.58", "0.232", "Negligible impact (+0.11 MAE)."],
            ["Student C Offline (Volatility20=NaN)", "15.81", "11.10", "0.099", "Graceful degradation (+0.63 MAE)."],
            ["Student B Offline (TrendStrength=NaN)", "19.22", "16.54", "-0.331", "Operational via native NaN routing."],
            ["All Peer APIs Offline (Cold Start)", "20.83", "18.04", "-0.565", "Zero crashes; HTTP 200 via fallback."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Per-Token Performance Breakdown (8 Supported Cryptocurrencies)")
    add_p("Evaluating the deployed model on each coin’s chronological hold-out test partition (104 daily observations per coin up to October 2026 data in kraken_ohlcv_daily.csv, totaling 832 panel test observations):")

    table_per_token = doc.add_table(rows=1, cols=5)
    format_table(
        table_per_token,
        [1.0, 1.4, 1.4, 1.4, 2.3],
        ["Token", "Model Test MAE", "Persistence MAE", "MAE Difference", "Generalisation Finding"],
        [
            ["BTC", "9.00", "10.68", "-15.7%", "Baseline asset; solid error reduction."],
            ["ETH", "10.03", "11.52", "-12.9%", "Reliable cross-asset generalization."],
            ["SOL", "12.74", "13.91", "-8.4%", "High beta momentum tracking."],
            ["XRP", "11.39", "13.78", "-17.4%", "Calm consolidation regime."],
            ["DOGE", "11.24", "13.90", "-19.1%", "Volatile volume-driven regime."],
            ["XMR", "10.02", "8.56", "+17.0%", "Worse than persistence (17% worse); hypothesized divergence in privacy-token market structure."],
            ["XLM", "14.91", "16.87", "-11.6%", "Significant absolute error reduction on wide swings."],
            ["TRX", "4.42", "4.79", "-7.9%", "Strongest overall accuracy; low tracking error."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Residual Diagnostics & Forecast Dynamics")
    add_p("Residual analysis on out-of-sample test errors (Residual = y_true - y_pred):\n"
          "• Mean Error (μ): +4.08 (moderate average under-prediction bias across the panel hold-out).\n"
          "• Median Error: +1.82 (confirming positive bias).\n"
          "• Standard Deviation (σ): 14.07 (consistent with hold-out test RMSE of 14.64, spanning -37.48 to +53.94).\n"
          "• Forecast Distribution: Standard deviation is about 9 (8.9) with values ranging from 35 to 80, reflecting central compression relative to actual test values (16.7 std).\n"
          "• Directional Accuracy: Correctly predicts the direction of change on ~68% of test days.\n"
          "• Decision Band Accuracy: 54% classification agreement across the five operational bands (below 25, 25–45, 45–65, 65–80, 80+).\n"
          "• Residual Skewness: +0.93 (positive tail skew). Error dispersion widens during explosive bullish breakout regimes where market prices expand faster than 20-day moving averages.")

    add_h3("Normalized Feature Importance (Split Gain)")
    table_imp = doc.add_table(rows=1, cols=3)
    format_table(
        table_imp,
        [2.0, 1.5, 3.0],
        ["Feature Name", "Originating Role", "Normalized Gain Importance"],
        [
            ["TrendStrength", "Student B", "45.74%"],
            ["Return20", "Student A", "36.65%"],
            ["RelativeVolume", "Student D", "9.69%"],
            ["Volatility20", "Student C", "7.92%"]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_h3("Multi-Asset Live Operational Verification Table")
    add_p("Live HTTP calls to the deployed /predict endpoint across all eight cryptocurrencies returned HTTP 200 with valid, non-trivial scores and identical live Kraken candle dates (2026-10-22). Provenance logging verified that owned features were tagged owned_student_a, while peer features TrendStrength and RelativeVolume were resolved via live HTTP calls to peer microservices (peer_student_b_api and peer_student_d_api). Student C's Volatility20 utilized the resilient fallback_local_calculation because Student C was unallocated within Group 06:")
    table_live = doc.add_table(rows=1, cols=6)
    format_table(
        table_live,
        [1.0, 1.3, 1.1, 1.1, 1.8, 1.2],
        ["Token", "Asset Name", "Live Score", "Date", "Feature Provenance", "HTTP Status"],
        [
            ["BTC", "Bitcoin", "52.60", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["ETH", "Ethereum", "44.91", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["XRP", "Ripple", "44.67", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["SOL", "Solana", "44.56", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["DOGE", "Dogecoin", "40.83", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["XMR", "Monero", "70.66", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["XLM", "Stellar", "36.96", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"],
            ["TRX", "Tron", "53.57", "2026-10-22", "B & D live peer APIs; C fallback", "HTTP 200 (Live)"]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    # ==================== 4. BUSINESS IMPACT & ETHICAL CONSIDERATIONS ====================
    add_h1("4) Business Impact, Ethics & Limitations")
    add_p("The Asset Performance Index reduces complex multi-variable market data into an intuitive, normalized 0–100 score. While highly effective for watchlist ranking and comparative research, its moderate predictive variance (R² = 0.227 across the panel hold-out) means it must be utilized as an analytical screening tool rather than an autonomous trade execution engine.")

    # Risk Register & Mitigation Matrix (HD Upgrade)
    add_h2("Risk Register & Mitigation Matrix")
    table_risk = doc.add_table(rows=1, cols=5)
    format_table(
        table_risk,
        [1.2, 1.8, 1.0, 1.0, 2.0],
        ["Risk ID & Domain", "Risk Description & Threat Scenario", "Likelihood", "Impact", "Mitigation Strategy & Implemented Controls"],
        [
            ["R1: Model Risk", "Macro market regime shifts cause out-of-distribution drift between train and test.", "Medium", "High", "Regularized shallow trees (depth 2), L1/L2 shrinkage, carry-forward benchmarking, disclosed +4.08 error offset."],
            ["R2: Service Risk", "Peer microservices sleep on Render free tier, causing HTTP timeouts.", "High", "Medium", "Non-blocking ThreadPoolExecutor with 4.0s timeout and resilient local calculation fallback with provenance logging."],
            ["R3: Financial Harm", "End-users interpret experimental 0–100 index as financial or trading advice.", "High", "High", "Prominent UI disclaimers, educational screening framing, zero autonomous execution endpoints."],
            ["R4: Data Ingestion", "Kraken REST API rate limiting or temporary exchange downtime.", "Medium", "Low", "Client-side 30-minute memory buffer caching with graceful stale-data indicators."],
            ["R5: Asset Bias", "Idiosyncratic altcoins (e.g. XMR) perform worse than persistence.", "Medium", "Medium", "Pooled multi-token training with transparent disclosure of per-token error differences in the UI."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(6)

    add_callout("INDIGENOUS DATA SOVEREIGNTY STATEMENT", "The platform processes exclusively publicly aggregated numerical market data (OHLCV daily candles) sourced from the Kraken public REST API. It does not collect, store, or process any demographic, cultural, spatial, or personal data relating to Indigenous peoples, communities, or territories. Group 06 commits to strict adherence to the CARE Principles for Indigenous Data Governance (Collective Benefit, Authority to Control, Responsibility, and Ethics; Tiakiwai et al., 2020) and the Maiam nayri Wingara Indigenous Data Sovereignty Principles should any community-specific data ever be integrated.")
    
    add_callout("GENERATIVE AI ACKNOWLEDGEMENT", "Generative AI assistance (Claude 3.7 Sonnet and Google Gemini) was utilized during development strictly as an assistive pair-programming and editorial aid for drafting FastAPI route boilerplate, validating Pydantic schemas, structuring Pytest fixtures, and formatting report tables. All mathematical formulations, feature definitions, target variable engineering, Optuna hyperparameter bounds, machine learning modeling, empirical evaluations, and written analytical findings were independently designed, implemented, executed, verified, and audited by the group members.")

    # ==================== 5. CONTRIBUTION EVIDENCE ====================
    add_h1("5) Contribution Evidence & Collaboration Record")
    add_p("The table below details Student A's (Aryan Goel, 26040826) concrete, verifiable technical deliverables, evidenced directly by submitted repository files, working cloud deployments, and git repository branches.")

    table_contrib = doc.add_table(rows=1, cols=3)
    format_table(
        table_contrib,
        [1.8, 2.2, 2.5],
        ["Repository / Area", "Delivered by Student A", "Verifiable Evidence / Record"],
        [
            ["Experiments Repo\n(Cookiecutter / Notebooks)", "Designed and executed notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb and src/student_a/train.py: dynamic Kraken ingestion, quality audit, feature engineering, Optuna 40-trial tuning with chronological embargo, 5-model benchmarking, residual diagnostics, and model serialization.", "Files in Zip/Repo: notebooks/36120_26SP_AT3_Group06_StudentA_26040826_experiment.ipynb, src/student_a/, models/student_a/student_a_xgboost_api.joblib, models/student_a/metadata.json\nBranch: Student_A_26040826\nRepo: https://github.com/16aryan/36120-26SP-AT3-Group06-experiments\nPR #3: Merged into main"],
            ["Student A API Repo\n(FastAPI / Render)", "Built independent production FastAPI service with 5 contract-compliant endpoints (/ , /health , /features , /predict , /model-metadata), top-level error contract, Dockerfile, live HTTP peer calls (B & D) with resilient fallback, and 10 automated unit tests.", "Files in Zip/Repo: app/main.py, tests/test_api.py, Dockerfile, render.yaml\nRepo: https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api\nLive URL: https://three6120-26sp-at3-group06-studenta.onrender.com\nTests: 10/10 passing"],
            ["Streamlit UI Repo\n(Frontend Dashboard)", "Implemented platform shell, segmented CSS navigation, 2x2 multi-student grid, and students/student_a.py: 7-day prediction gauge, feature importance bar chart, owned feature metrics, 8-coin dropdown, and resilient fallback error guards.", "Files in Zip/Repo: students/student_a.py, app/main.py, requirements.txt\nBranch: student_A_26040826\nRepo: https://github.com/16aryan/36120-26SP-AT3-Group06-streamlit\nLive App: https://36120-26sp-at3-group06-app-aml.streamlit.app/\nPR #1: Reviewed by Dhruv Sharma (Student B) and Kang Fu (Student D)"],
            ["Peer Microservice Integration & Fallback", "Implemented asynchronous HTTP requests to peer endpoints (TrendStrength from B, Volatility20 from C, RelativeVolume from D) with 4.0s timeout and automated local calculation fallback with feature_sources provenance tracking.", "Evidence in Code: Implemented in app/main.py lines 151–178 (DEFAULT_PEER_TIMEOUT = 4.0s) and lines 309–345; verified live via feature_sources JSON output in live POST /predict responses."],
            ["Team Coordination & Collaboration", "Contributed to group repository registry (github.txt), synchronized dependency definitions under Python 3.12, and aligned microservice response schemas across team roles.", "Evidence Artifacts: github.txt in Streamlit repository; requirements.txt environment synchronization across repositories.\nMeeting Records: Weekly sprint syncs via Teams/Discord (Tues & Fri); Milestone 1 (15 Aug 2026), Milestone 2 (12 Sep 2026), Milestone 3 (05 Oct 2026), Final Submission Review (18 Oct 2026)."]
        ]
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(10)

    # ==================== 6. ACADEMIC REFERENCES ====================
    add_h1("6) References")
    add_p("Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (pp. 2623–2631).\n\n"
          "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794).\n\n"
          "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30, 3146–3154.\n\n"
          "Kraken Exchange. (2026). Kraken REST API Documentation: Public Market Data (OHLC Endpoint). Payward Inc. https://docs.kraken.com/api/docs/rest-api/get-ohlc-data\n\n"
          "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.\n\n"
          "Tiakiwai, S. J., Hudson, M., & Carroll, S. R. (2020). The CARE Principles for Indigenous Data Governance. Research Data Alliance International Indigenous Data Sovereignty Interest Group.")

    # Save Word document
    root_dir = Path(__file__).resolve().parent.parent
    output_path = root_dir / "Student_A_Asset_Performance_Analytics_Report.docx"
    doc.save(str(output_path))
    print(f"Report successfully saved to: {output_path}")

if __name__ == "__main__":
    create_report()
