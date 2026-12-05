import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.metrics import r2_score, mean_squared_error


def nelson_siegel(tau: np.ndarray, b0: float, b1: float, b2: float, lam: float) -> np.ndarray:
    x = np.maximum(tau / lam, 1e-6)
    f1 = (1.0 - np.exp(-x)) / x
    f2 = f1 - np.exp(-x)
    return b0 + b1 * f1 + b2 * f2


def svensson(tau: np.ndarray, b0: float, b1: float, b2: float, b3: float, lam1: float, lam2: float) -> np.ndarray:
    x1 = np.maximum(tau / lam1, 1e-6)
    x2 = np.maximum(tau / lam2, 1e-6)
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = ((1.0 - np.exp(-x2)) / x2) - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def fit_yield_curves(filepath: str = "data/yield_curve_history.csv"):
    df = pd.read_csv(filepath)
    latest_date = df["CurveDate"].max()
    sub = df[(df["CurveDate"] == latest_date) & (df["Currency"] == "INR")].sort_values("Tenor_Years")

    tau = sub["Tenor_Years"].values
    y_obs = sub["Yield"].values

    # Fit Nelson-Siegel
    res_ns = minimize(
        lambda p: np.sum((y_obs - nelson_siegel(tau, *p)) ** 2),
        x0=[0.07, -0.01, 0.01, 1.5],
        bounds=[(0.0, 0.25), (-0.2, 0.2), (-0.2, 0.2), (0.1, 10.0)],
    )
    y_ns = nelson_siegel(tau, *res_ns.x)

    # Fit Svensson
    res_sv = minimize(
        lambda p: np.sum((y_obs - svensson(tau, *p)) ** 2),
        x0=[0.07, -0.01, 0.01, 0.005, 1.5, 4.0],
        bounds=[(0.0, 0.25), (-0.2, 0.2), (-0.2, 0.2), (-0.2, 0.2), (0.1, 10.0), (0.1, 15.0)],
    )
    y_sv = svensson(tau, *res_sv.x)

    print(f"=== Yield Curve Fit Summary ({latest_date}, INR) ===")
    print(f"Nelson-Siegel -> R2: {r2_score(y_obs, y_ns):.6f}, RMSE: {np.sqrt(mean_squared_error(y_obs, y_ns)):.6f}")
    print(f"Svensson      -> R2: {r2_score(y_obs, y_sv):.6f}, RMSE: {np.sqrt(mean_squared_error(y_obs, y_sv)):.6f}")

    os.makedirs("outputs/charts", exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(tau, y_obs * 100, "ko-", label="Observed Spot Yield")
    plt.plot(tau, y_ns * 100, "b--", label="Nelson-Siegel Fit")
    plt.plot(tau, y_sv * 100, "r-.", label="Svensson Fit")
    plt.title(f"INR Yield Curve Fitting ({latest_date})")
    plt.xlabel("Tenor (Years)")
    plt.ylabel("Yield (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/charts/yield_curve_fit.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    fit_yield_curves()