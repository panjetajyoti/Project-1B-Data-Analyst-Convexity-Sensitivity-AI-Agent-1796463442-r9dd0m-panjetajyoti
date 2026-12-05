import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class BondRiskMC:
    def __init__(self, portfolio_df: pd.DataFrame, n_sims: int = 1000, seed: int = 42):
        self.portfolio = portfolio_df.copy()
        self.n_sims = n_sims
        self.seed = seed
        self.total_mv = self.portfolio["MarketValue_INR"].sum()
        self.port_dur = (self.portfolio["ModifiedDuration"] * self.portfolio["PortfolioWeight"]).sum()
        self.port_conv = (self.portfolio["Convexity"] * self.portfolio["PortfolioWeight"]).sum()
        self.results_df = None

    def run_three_factor_simulation(self, vol_p: float = 0.01, vol_t: float = 0.005, vol_b: float = 0.003) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        # Correlation matrix: Parallel-Twist=-0.3, Parallel-Butterfly=0.1, Twist-Butterfly=0.2
        corr = np.array([
            [1.0, -0.3, 0.1],
            [-0.3, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ])
        chol = np.linalg.cholesky(corr)
        z = rng.standard_normal((self.n_sims, 3))
        correlated_z = z @ chol.T

        parallel = correlated_z[:, 0] * vol_p
        twist = correlated_z[:, 1] * vol_t
        butterfly = correlated_z[:, 2] * vol_b

        # Effective curve shock combining level, slope, and curvature sensitivities
        effective_dy = parallel + 0.35 * twist + 0.15 * butterfly
        pnl_dur = -self.port_dur * effective_dy * self.total_mv
        pnl_conv = 0.5 * self.port_conv * (effective_dy ** 2) * self.total_mv
        pnl_total = pnl_dur + pnl_conv

        self.results_df = pd.DataFrame({
            "ScenarioID": np.arange(1, self.n_sims + 1),
            "ParallelShift_bps": parallel * 10000,
            "TwistFactor_bps": twist * 10000,
            "ButterflyFactor_bps": butterfly * 10000,
            "PnL_DurationEffect_INR": pnl_dur,
            "PnL_ConvexityEffect_INR": pnl_conv,
            "PnL_Total_INR": pnl_total,
            "PnL_Pct": (pnl_total / self.total_mv) * 100.0,
        })
        return self.results_df

    def risk_metrics(self, pnl_series: pd.Series) -> dict:
        var_95 = np.percentile(pnl_series, 5)
        var_99 = np.percentile(pnl_series, 1)
        cvar_95 = pnl_series[pnl_series <= var_95].mean()
        cvar_99 = pnl_series[pnl_series <= var_99].mean()
        return {
            "VaR_95_INR": var_95,
            "VaR_99_INR": var_99,
            "CVaR_95_INR": cvar_95,
            "CVaR_99_INR": cvar_99,
            "Max_Loss_INR": pnl_series.min(),
            "Max_Gain_INR": pnl_series.max(),
        }

    def plot_pnl_distribution(self, pnl_series: pd.Series, out_dir: str = "outputs/charts"):
        os.makedirs(out_dir, exist_ok=True)
        metrics = self.risk_metrics(pnl_series)
        plt.figure(figsize=(9, 5))
        plt.hist(pnl_series / 1e6, bins=40, color="#4a7c59", edgecolor="black", alpha=0.8)
        plt.axvline(metrics["VaR_95_INR"] / 1e6, color="orange", linestyle="--", linewidth=2, label="VaR 95%")
        plt.axvline(metrics["VaR_99_INR"] / 1e6, color="red", linestyle="--", linewidth=2, label="VaR 99%")
        plt.title("Monte Carlo Portfolio P&L Distribution (INR Millions)")
        plt.xlabel("Portfolio P&L (INR Millions)")
        plt.ylabel("Frequency")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "mc_pnl_distribution.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    portfolio_df = pd.read_csv("data/bond_portfolio_data.csv")
    mc = BondRiskMC(portfolio_df, n_sims=1000)
    sim_df = mc.run_three_factor_simulation()
    print("=== Simulated 3-Factor Monte Carlo Risk Metrics ===")
    for k, v in mc.risk_metrics(sim_df["PnL_Total_INR"]).items():
        print(f"{k}: {v:,.2f}")

    provided_mc = pd.read_csv("data/monte_carlo_scenarios.csv")
    print("\n=== Provided Dataset (monte_carlo_scenarios.csv) Risk Metrics ===")
    for k, v in mc.risk_metrics(provided_mc["PnL_Total_INR"]).items():
        print(f"{k}: {v:,.2f}")

    mc.plot_pnl_distribution(provided_mc["PnL_Total_INR"])