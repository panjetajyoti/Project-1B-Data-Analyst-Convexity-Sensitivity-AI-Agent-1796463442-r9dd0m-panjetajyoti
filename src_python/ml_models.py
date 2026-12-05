import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


FEATURES = ["CouponRate", "YearsToMaturity", "YieldToMaturity", "ModifiedDuration", "Convexity"]
TARGET = "CleanPrice"


def evaluate_predictions(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def train_and_evaluate_models(filepath: str = "data/bond_portfolio_data.csv", model_dir: str = "outputs/models"):
    os.makedirs(model_dir, exist_ok=True)
    df = pd.read_csv(filepath).dropna(subset=FEATURES + [TARGET])
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42),
        "NeuralNetwork": MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42),
    }

    results = []
    for name, model in models.items():
        if name == "NeuralNetwork":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        metrics = evaluate_predictions(y_test, preds)
        metrics["Model"] = name
        results.append(metrics)
        joblib.dump(model, os.path.join(model_dir, f"{name}.joblib"))

    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    results_df = pd.DataFrame(results)[["Model", "RMSE", "MAE", "R2"]]
    results_df.to_csv(os.path.join(model_dir, "ml_model_comparison.csv"), index=False)

    # Feature importance chart (XGBoost)
    xgb_model = models["XGBoost"]
    plt.figure(figsize=(7, 4))
    plt.barh(FEATURES, xgb_model.feature_importances_, color="#2b5c8f")
    plt.title("XGBoost Feature Importance for Bond Price Prediction")
    plt.xlabel("Importance")
    plt.tight_layout()
    os.makedirs("outputs/charts", exist_ok=True)
    plt.savefig("outputs/charts/xgb_feature_importance.png", dpi=150)
    plt.close()

    return results_df


if __name__ == "__main__":
    summary = train_and_evaluate_models()
    print("=== ML Model Comparison ===")
    print(summary.to_string(index=False))