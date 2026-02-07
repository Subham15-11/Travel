import numpy as np
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from data_loader import load_data
from data_preprocessing import preprocess_hotels
from feature_engineering import hotel_features


# =========================
# MLflow Setup
# =========================
mlflow.set_tracking_uri("file:///D:/Labmentiix/Travel/ML/mlruns")
mlflow.set_experiment("Hotel Total Cost Prediction 2")


# =========================
# Metrics
# =========================
def regression_metrics(y_true, y_pred):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-8))) * 100
    return rmse, mae, r2, mape


# =========================
# Train & log
# =========================
def train_and_log(model, model_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        print(f"\nTraining {model_name}")

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse, mae, r2, mape = regression_metrics(y_test, preds)

        mlflow.log_param("model", model_name)
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2, "mape": mape})

        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_train.iloc[:5],
        )

        print(f"{model_name} done | RMSE={rmse:.6f}")
        return {"model": model, "rmse": rmse}


# =========================
# Main
# =========================
def main():
    _, _, hotels = load_data()

    hotels = preprocess_hotels(hotels)
    hotels = hotel_features(hotels)

    TARGET = "total"

    X = hotels.drop(columns=[TARGET, "date"], errors="ignore")
    y = hotels[TARGET]

    # Keep numeric only (VERY IMPORTANT)
    X = X.select_dtypes(include=["int64", "float64"])

    # 🔒 SAVE FEATURE SCHEMA (CRITICAL FIX)
    feature_names = X.columns.tolist()
    joblib.dump(feature_names, "models/hotel_features.pkl")

    print("Hotel model features:")
    print(feature_names)
    print("Feature count:", len(feature_names))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1, random_state=42
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1
        ),
    }

    results = {}

    for name, model in models.items():
        results[name] = train_and_log(model, name, X_train, X_test, y_train, y_test)

    best_model_name = min(results, key=lambda x: results[x]["rmse"])
    best_model = results[best_model_name]["model"]

    joblib.dump(best_model, "models/best_hotel_model2.pkl")

    print("\nBEST HOTEL MODEL")
    print("Model:", best_model_name)
    print("Saved successfully")


if __name__ == "__main__":
    main()
