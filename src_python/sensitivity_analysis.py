import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FEATURES = ["CouponRate", "YearsToMaturity", "YieldToMaturity", "ModifiedDuration", "Convexity"]


def run_sensitivity_comparison(filepath: str = "data/bond_portfolio_data.csv"):
    df = pd.read_csv(filepath)
    sample_bond = df.iloc[0].copy()

    rf = joblib.load("outputs/models/RandomForest.joblib")
    xgb = joblib.load("outputs/models/XGBoost.joblib")
    nn = joblib.load("outputs/models/NeuralNetwork.joblib")
    scaler = joblib.load("outputs/models/scaler.joblib")

    dy_grid = np.linspace(-0.02, 0.02, 50)
    rows = []
    base_price = sample_bond["CleanPrice"]
    mod_dur = sample_bond["ModifiedDuration"]
    conv = sample_bond["Convexity"]

    for dy in dy_grid:
        perturbed = pd.DataFrame([{
            "CouponRate": sample_bond["CouponRate"],
            "YearsToMaturity": sample_bond["YearsToMaturity"],
            "YieldToMaturity": sample_bond["YieldToMaturity"] + dy,
            "ModifiedDuration": mod_dur,
            "Convexity": conv,
        }])
        p_rf = rf.predict(perturbed)[0]
        p_xgb = xgb.predict(perturbed)[0]
        p_nn = nn.predict(scaler.transform(perturbed))[0]
        p_ens = (0.35 * p_rf + 0.45 * p_xgb + 0.20 * p_nn)

        analytical_pct = (-mod_dur * dy + 0.5 * conv * (dy ** 2)) * 100.0
        ensemble_pct = ((p_ens - base_price) / base_price) * 100.0

        rows.append({
            "Yield_Shift_bps": dy * 10000,
            "Analytical_Pct_Change": analytical_pct,
            "RF_Price": p_rf,
            "XGB_Price": p_xgb,
            "NN_Price": p_nn,
            "Ensemble_Pct_Change": ensemble_pct,
        })

    out_df = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    out_df.to_csv("outputs/ml_vs_analytical_sensitivity.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(out_df["Yield_Shift_bps"], out_df["Analytical_Pct_Change"], label="Analytical (Dur + Conv)", linewidth=2)
    plt.plot(out_df["Yield_Shift_bps"], out_df["Ensemble_Pct_Change"], label="ML Ensemble", linestyle="--", linewidth=2)
    plt.title("ML Ensemble vs Analytical Price Sensitivity (-200bps to +200bps)")
    plt.xlabel("Yield Shift (bps)")
    plt.ylabel("Price Change (%)")
    plt.legend()
    plt.tight_layout()
    os.makedirs("outputs/charts", exist_ok=True)
    plt.savefig("outputs/charts/ml_vs_analytical_sensitivity.png", dpi=150)
    plt.close()
    print("Sensitivity analysis saved to outputs/ml_vs_analytical_sensitivity.csv")


if __name__ == "__main__":
    run_sensitivity_comparison()