import os
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

os.makedirs("excel", exist_ok=True)
wb = Workbook()

header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
header_font = Font(color="FFFFFF", bold=True)

def style_header(ws):
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font

# Tab 1: Bond Pricing & Duration Validation (Formula-driven)
ws1 = wb.active
ws1.title = "1_Bond_Pricing_Validation"
ws1.append(["Bond Name", "Settlement", "Maturity", "Coupon", "YTM", "Redemption", "Freq", "Excel_Price_Formula", "Excel_MacDur_Formula", "Excel_ModDur_Formula"])
style_header(ws1)

bonds = [
    ["7.26% GOI 2033", "2024-10-31", "2033-10-31", 0.0726, 0.0735, 100, 2],
    ["91-Day T-Bill", "2024-10-31", "2025-01-30", 0.0001, 0.0650, 100, 2],
    ["8.50% AAA Corp 2027", "2024-10-31", "2027-10-31", 0.0850, 0.0820, 100, 2],
    ["7.54% GOI 2036", "2024-10-31", "2036-10-31", 0.0754, 0.0740, 100, 2],
    ["6.10% GOI 2054", "2024-10-31", "2054-10-31", 0.0610, 0.0715, 100, 2],
]
for idx, b in enumerate(bonds, start=2):
    ws1.append(b + [
        f"=PRICE(DATEVALUE(B{idx}),DATEVALUE(C{idx}),D{idx},E{idx},F{idx},G{idx})",
        f"=DURATION(DATEVALUE(B{idx}),DATEVALUE(C{idx}),D{idx},E{idx},G{idx})",
        f"=MDURATION(DATEVALUE(B{idx}),DATEVALUE(C{idx}),D{idx},E{idx},G{idx})",
    ])

# Tab 2: Duration & Convexity Sensitivity Formulas
ws2 = wb.create_sheet("2_Duration_Convexity")
ws2.append(["BondID", "CleanPrice", "ModifiedDuration", "Convexity", "YieldShift_dy", "Dur_Impact_Pct", "Conv_Impact_Pct", "Total_Est_Change_Pct"])
style_header(ws2)
df_port = pd.read_csv("data/bond_portfolio_data.csv").head(15)
for idx, row in df_port.iterrows():
    r = idx + 2
    ws2.append([
        row["BondID"], float(row["CleanPrice"]), float(row["ModifiedDuration"]), float(row["Convexity"]), 0.01,
        f"=-C{r}*E{r}",
        f"=0.5*D{r}*(E{r}^2)",
        f"=F{r}+G{r}",
    ])

# Tab 3: Portfolio Aggregation Crosscheck
ws3 = wb.create_sheet("3_Portfolio_Aggregation")
ws3.append(["BondID", "MarketValue_INR", "PortfolioWeight", "ModifiedDuration", "Convexity", "Weighted_ModDur", "Weighted_Conv"])
style_header(ws3)
df_full = pd.read_csv("data/bond_portfolio_data.csv")
for idx, row in df_full.iterrows():
    r = idx + 2
    ws3.append([
        row["BondID"], float(row["MarketValue_INR"]),
        f"=B{r}/SUM($B$2:$B$301)",
        float(row["ModifiedDuration"]), float(row["Convexity"]),
        f"=C{r}*D{r}", f"=C{r}*E{r}",
    ])
ws3.append(["TOTAL PORTFOLIO", "=SUM(B2:B301)", "=SUM(C2:C301)", "", "", "=SUM(F2:F301)", "=SUM(G2:G301)"])

# Tab 4: VaR Validation (Parametric vs Monte Carlo)
ws4 = wb.create_sheet("4_VaR_Validation")
ws4.append(["ScenarioID", "PnL_Total_INR", "Metric", "Formula_Value"])
style_header(ws4)
df_mc = pd.read_csv("data/monte_carlo_scenarios.csv")
for idx, row in df_mc.iterrows():
    ws4.append([int(row["ScenarioID"]), float(row["PnL_Total_INR"]), "", ""])
ws4["C2"], ws4["D2"] = "MC VaR 95% (INR)", "=PERCENTILE.INC(B2:B1001, 0.05)"
ws4["C3"], ws4["D3"] = "MC VaR 99% (INR)", "=PERCENTILE.INC(B2:B1001, 0.01)"
ws4["C4"], ws4["D4"] = "MC CVaR 95% (INR)", "=AVERAGEIF(B2:B1001, \"<=\"&D2)"
ws4["C5"], ws4["D5"] = "Parametric VaR 95% (1-day, 6bps vol)", "=-'3_Portfolio_Aggregation'!B302 * '3_Portfolio_Aggregation'!F302 * 1.645 * 0.0006"

# Tab 5: Nelson-Siegel Yield Curve vs Actual
ws5 = wb.create_sheet("5_Yield_Curve_Fit")
ws5.append(["Tenor_Years", "TenorLabel", "Observed_Yield", "NS_Beta0", "NS_Beta1", "NS_Beta2", "NS_Lambda", "NS_Fitted_Yield", "Squared_Error"])
style_header(ws5)
df_yc = pd.read_csv("data/yield_curve_history.csv")
latest = df_yc[df_yc["CurveDate"] == df_yc["CurveDate"].max()].sort_values("Tenor_Years")
for idx, (_, row) in enumerate(latest.iterrows(), start=2):
    ws5.append([
        float(row["Tenor_Years"]), row["TenorLabel"], float(row["Yield"]),
        0.0725, -0.0095, 0.0045, 1.8,
        f"=D{idx}+E{idx}*((1-EXP(-A{idx}/G{idx}))/(A{idx}/G{idx}))+F{idx}*(((1-EXP(-A{idx}/G{idx}))/(A{idx}/G{idx}))-EXP(-A{idx}/G{idx}))",
        f"=(C{idx}-H{idx})^2",
    ])

wb.save("excel/421_Jyoti_ValidationWorkbook.xlsx")
print("Generated excel/421_Jyoti_ValidationWorkbook.xlsx successfully!")