import numpy as np
import pandas as pd
from scipy.stats import chi2


def kupiec_pof_test(actual_pnl: np.ndarray, var_threshold: float, confidence: float = 0.95) -> dict:
    n = len(actual_pnl)
    breaches = int(np.sum(actual_pnl < var_threshold))
    p = 1.0 - confidence
    p_hat = max(breaches / n, 1e-8)

    lr_pof = -2.0 * (
        (n - breaches) * np.log(1.0 - p) + breaches * np.log(p)
        - ((n - breaches) * np.log(1.0 - p_hat) + breaches * np.log(p_hat))
    )
    p_value = float(1.0 - chi2.cdf(lr_pof, df=1))
    return {
        "Observations": n,
        "Confidence_Level": confidence,
        "Expected_Breaches": round(n * p, 2),
        "Actual_Breaches": breaches,
        "Kupiec_LR_Stat": round(float(lr_pof), 4),
        "P_Value": round(p_value, 4),
    }


if __name__ == "__main__":
    mc_df = pd.read_csv("data/monte_carlo_scenarios.csv")
    pnl = mc_df["PnL_Total_INR"].values
    var_95 = np.percentile(pnl, 5)
    print("=== Kupiec POF VaR Backtest ===")
    print(kupiec_pof_test(pnl, var_95, confidence=0.95))