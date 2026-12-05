# Convexity Sensitivity AI Agent & Bond Risk Lab

Quantitative fixed-income portfolio risk analytics and simulation project built for **Pinnacle Fixed Income Partners** (300 bonds across Indian Government Securities, SDLs, Corporate Bonds, and International Sovereigns) as part of the Zetheta Data Analyst project track[cite: 2].

## Overview

This repository implements an end-to-end fixed-income interest-rate risk framework covering:
* **Bond Pricing & Sensitivity Analytics:** Bond price, Macaulay duration, modified duration, convexity, DV01, and Key Rate Duration (KRD) across maturity buckets[cite: 4, 5, 6, 48, 49].
* **Portfolio & Stress Analytics:** Market-value-weighted duration/convexity, credit rating/sector/currency/tenor breakdowns, and parallel + non-parallel (steepening, flattening, butterfly, inversion) scenario P&L[cite: 7, 8, 48, 49].
* **Monte Carlo Simulation & Tail Risk:** Parallel and 3-factor correlated interest-rate simulations (using Cholesky decomposition), 95%/99% VaR and CVaR, and Kupiec POF backtesting[cite: 9, 10, 27, 50].
* **Machine Learning & Explainability:** Random Forest, XGBoost, and Neural Network models for bond price prediction, ML vs. analytical sensitivity comparison (`-200 bps` to `+200 bps`), and SHAP feature explainability[cite: 10, 51, 52].
* **Yield Curve Modelling:** Nelson-Siegel and Svensson parametric curve fitting on historical INR yield curve data[cite: 12, 52].
* **R Analytics, Excel Validation & Power BI:** R modelling/sensitivity scripts, a formula-driven Excel validation workbook, a Power BI dashboard with DAX measures, and technical documentation (**Bond Risk Lab** gamification design, case studies, and main report)[cite: 30, 52, 53, 55, 56].

## Repository Structure

* `Data/` — Input datasets (`bond_portfolio_data.csv`, `yield_curve_history.csv`, `monte_carlo_scenarios.csv`)[cite: 22, 23, 24]
* `src_python/` — Modular Python scripts (`.py`) for bond pricing, portfolio analytics, KRD, Monte Carlo simulation, ML models, sensitivity analysis, yield curve fitting, SHAP explainability, VaR backtesting, Excel generation, and report generation[cite: 48, 49, 50, 51, 52, 55]
* `src_r/` — R scripts (`duration_convexity_analysis.R`, `sensitivity_visualization.R`) and sensitivity outputs[cite: 52, 56]
* `excel/` — Formula-driven Excel validation workbook (`421_Jyoti_ValidationWorkbook.xlsx`)[cite: 56]
* `powerbi/` — Power BI dashboard file (`.pbix`) and DAX measures[cite: 53, 56]
* `docs/` — Main technical report (`421_Jyoti_MainReport.pdf`) and project documentation[cite: 55, 58]
* `outputs/` — Generated charts, trained models, and sensitivity outputs
* `requirements.txt` — Python dependencies[cite: 59]
* `.gitignore` — Excludes cache, environment, and sensitive files[cite: 67]

## Setup & Execution

1. **Install Python dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run Python analytics scripts:**
   ```powershell
   python src_python/bond_pricing.py
   python src_python/portfolio_analytics.py
   python src_python/key_rate_duration.py
   python src_python/monte_carlo.py
   python src_python/ml_models.py
   python src_python/sensitivity_analysis.py
   python src_python/yield_curve.py
   python src_python/shap_explainability.py
   python src_python/var_backtest.py
