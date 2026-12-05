import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
from ml_models import FEATURES


def run_shap_analysis(filepath: str = "data/bond_portfolio_data.csv"):
    os.makedirs("outputs/charts", exist_ok=True)
    df = pd.read_csv(filepath).dropna(subset=FEATURES)
    X = df[FEATURES]

    xgb_model = joblib.load("outputs/models/XGBoost.joblib")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X)

    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("outputs/charts/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("SHAP summary plot saved to outputs/charts/shap_summary.png")


if __name__ == "__main__":
    run_shap_analysis()