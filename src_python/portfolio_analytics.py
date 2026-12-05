import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_portfolio(filepath: str = "data/bond_portfolio_data.csv") -> pd.DataFrame:
    df = pd.read_csv(filepath)
    if "PortfolioWeight" not in df.columns or df["PortfolioWeight"].isnull().any():
        df["PortfolioWeight"] = df["MarketValue_INR"] / df["MarketValue_INR"].sum()
    return df


def compute_portfolio_metrics(df: pd.DataFrame) -> dict:
    total_mv = df["MarketValue_INR"].sum()
    port_mod_dur = (df["ModifiedDuration"] * df["PortfolioWeight"]).sum()
    port_conv = (df["Convexity"] * df["PortfolioWeight"]).sum()
    total_dv01 = (df["DV01_Per100Face"] * df["Quantity"] / 100.0).sum()

    return {
        "Total_MarketValue_INR": total_mv,
        "Portfolio_ModifiedDuration": port_mod_dur,
        "Portfolio_Convexity": port_conv,
        "Portfolio_Total_DV01_INR": total_dv01,
    }


def breakdown_by_dimension(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    df = df.copy()
    df["Dur_Contribution"] = df["ModifiedDuration"] * df["PortfolioWeight"]
    df["Conv_Contribution"] = df["Convexity"] * df["PortfolioWeight"]
    df["DV01_INR"] = df["DV01_Per100Face"] * df["Quantity"] / 100.0

    summary = (
        df.groupby(group_col, as_index=False)
        .agg(
            Bond_Count=("BondID", "count"),
            MarketValue_INR=("MarketValue_INR", "sum"),
            Weight=("PortfolioWeight", "sum"),
            Dur_Contribution=("Dur_Contribution", "sum"),
            Conv_Contribution=("Conv_Contribution", "sum"),
            DV01_INR=("DV01_INR", "sum"),
        )
        .sort_values("MarketValue_INR", ascending=False)
    )
    return summary


def estimate_price_impact(total_mv: float, mod_dur: float, conv: float, dy: float) -> dict:
    dur_pnl = -mod_dur * dy * total_mv
    conv_pnl = 0.5 * conv * (dy ** 2) * total_mv
    return {
        "Yield_Shift_bps": dy * 10000,
        "Duration_PnL_INR": dur_pnl,
        "Convexity_PnL_INR": conv_pnl,
        "Total_PnL_INR": dur_pnl + conv_pnl,
    }


def generate_charts(df: pd.DataFrame, out_dir: str = "outputs/charts"):
    os.makedirs(out_dir, exist_ok=True)
    by_rating = breakdown_by_dimension(df, "CreditRating")
    by_krd = breakdown_by_dimension(df, "KeyRateBucket")
    by_ccy = breakdown_by_dimension(df, "Currency")

    # 1. Duration Contribution by Rating
    plt.figure(figsize=(7, 5))
    plt.pie(by_rating["Dur_Contribution"], labels=by_rating["CreditRating"], autopct="%1.1f%%", startangle=140)
    plt.title("Modified Duration Contribution by Credit Rating")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "duration_by_rating.png"), dpi=150)
    plt.close()

    # 2. Key Rate Duration Bar Chart
    plt.figure(figsize=(8, 5))
    plt.bar(by_krd["KeyRateBucket"], by_krd["Dur_Contribution"], color="#2b5c8f")
    plt.title("Key Rate Duration Contribution by Tenor Bucket")
    plt.xlabel("Tenor Bucket")
    plt.ylabel("Duration Contribution")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "krd_bucket_bar.png"), dpi=150)
    plt.close()

    # 3. DV01 by Currency
    plt.figure(figsize=(8, 5))
    plt.bar(by_ccy["Currency"], by_ccy["DV01_INR"], color="#3b7a57")
    plt.title("Portfolio DV01 (INR) by Currency")
    plt.xlabel("Currency")
    plt.ylabel("DV01 (INR)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dv01_by_currency.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    portfolio_df = load_portfolio()
    metrics = compute_portfolio_metrics(portfolio_df)
    print("=== Portfolio Summary Metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:,.4f}")

    print("\n=== Breakdown by Credit Rating ===")
    print(breakdown_by_dimension(portfolio_df, "CreditRating").to_string(index=False))

    print("\n=== +100 bps Parallel Stress Impact ===")
    impact = estimate_price_impact(
        metrics["Total_MarketValue_INR"],
        metrics["Portfolio_ModifiedDuration"],
        metrics["Portfolio_Convexity"],
        0.01,
    )
    for k, v in impact.items():
        print(f"{k}: {v:,.2f}")

    generate_charts(portfolio_df)
    print("\nCharts saved to outputs/charts/")