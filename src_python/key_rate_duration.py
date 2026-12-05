import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from bond_pricing import bond_price


TENOR_BUCKETS = ["3M", "6M", "1Y", "2-3Y", "3-5Y", "5-7Y", "7-10Y", "10-15Y", "15-20Y", "20Y+"]


def key_rate_duration_single_bond(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2, bump: float = 0.0001) -> float:
    p_base = bond_price(face, coupon_rate, ytm, years, freq)
    p_up = bond_price(face, coupon_rate, ytm + bump, years, freq)
    p_dn = bond_price(face, coupon_rate, ytm - bump, years, freq)
    return float((p_dn - p_up) / (2.0 * p_base * bump))


def compute_portfolio_krd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Effective_KRD"] = df.apply(
        lambda r: key_rate_duration_single_bond(
            r["FaceValue"], r["CouponRate"], r["YieldToMaturity"], r["YearsToMaturity"], int(r["CouponFrequency"])
        ),
        axis=1,
    )
    df["Weighted_KRD"] = df["Effective_KRD"] * df["PortfolioWeight"]

    krd_summary = (
        df.groupby("KeyRateBucket", as_index=False)
        .agg(
            Bond_Count=("BondID", "count"),
            MarketValue_INR=("MarketValue_INR", "sum"),
            Portfolio_Weight=("PortfolioWeight", "sum"),
            KRD_Contribution=("Weighted_KRD", "sum"),
        )
    )
    return krd_summary, df


def steepening_scenario_pnl(df: pd.DataFrame) -> dict:
    # Short end +50 bps, belly +35 bps, long end +25 bps
    shock_map = {
        "3M": 0.0050, "6M": 0.0050, "1Y": 0.0050,
        "2-3Y": 0.0045, "3-5Y": 0.0040, "5-7Y": 0.0035,
        "7-10Y": 0.0030, "10-15Y": 0.0025, "15-20Y": 0.0025, "20Y+": 0.0025,
    }
    df = df.copy()
    df["Shock_dy"] = df["KeyRateBucket"].map(shock_map).fillna(0.0035)
    df["Bucket_PnL_INR"] = -df["Effective_KRD"] * df["Shock_dy"] * df["MarketValue_INR"]
    return {
        "Scenario": "Yield Curve Steepening (Short +50bps, Long +25bps)",
        "Total_Steepening_PnL_INR": df["Bucket_PnL_INR"].sum(),
    }


def plot_krd_heatmap(df: pd.DataFrame, out_dir: str = "outputs/charts"):
    os.makedirs(out_dir, exist_ok=True)
    pivot = df.pivot_table(
        values="Weighted_KRD",
        index="CreditRating",
        columns="KeyRateBucket",
        aggfunc="sum",
        fill_value=0.0,
    )
    plt.figure(figsize=(10, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu")
    plt.title("Key Rate Duration Heatmap (Credit Rating x Tenor Bucket)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "krd_heatmap.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    portfolio_df = pd.read_csv("data/bond_portfolio_data.csv")
    krd_table, enriched_df = compute_portfolio_krd(portfolio_df)
    print("=== Portfolio Key Rate Duration Vector ===")
    print(krd_table.to_string(index=False))
    print(f"\nSum of KRDs: {krd_table['KRD_Contribution'].sum():.4f}")
    print(f"Portfolio Modified Duration: {(portfolio_df['ModifiedDuration'] * portfolio_df['PortfolioWeight']).sum():.4f}")
    print("\nSteepening Scenario:", steepening_scenario_pnl(enriched_df))
    plot_krd_heatmap(enriched_df)