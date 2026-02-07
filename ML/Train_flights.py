import mlflow
import mlflow.sklearn
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from data_loader import load_data
from data_preprocessing import preprocess_flights
from feature_engineering import flight_features


# =========================
# MLflow setup
# =========================
mlflow.set_tracking_uri("file:///D:/Labmentiix/Travel/ML/mlruns")
mlflow.set_experiment("Flight Price Prediction 2")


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
# Train & log model
# =========================
def train_and_log(model, model_name, X_train, X_test, y_train, y_test):
    try:
        with mlflow.start_run(run_name=model_name):

            print(f"\nTraining {model_name}")

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            rmse, mae, r2, mape = regression_metrics(y_test, preds)

            mlflow.log_param("model_name", model_name)
            mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2, "mape": mape})

            mlflow.sklearn.log_model(
                model, artifact_path="model", input_example=X_train.iloc[:5]
            )

            print(f"{model_name} completed")
            print(f"RMSE : {rmse:.4f}")
            print(f"MAE  : {mae:.4f}")
            print(f"R²   : {r2:.4f}")
            print(f"MAPE : {mape:.2f}%")

            return rmse, model

    except Exception as e:
        print(f"ERROR training {model_name}")
        print(e)
        return np.inf, None


# =========================
# Main training pipeline
# =========================
def main():

    # Load data
    _, flights, _ = load_data()

    # Preprocessing + features
    flights = preprocess_flights(flights)
    flights = flight_features(flights)

    TARGET = "price"

    X = flights.drop(columns=[TARGET, "date"], errors="ignore")
    y = flights[TARGET]

    # Keep numeric features only
    X = X.select_dtypes(include=["int64", "float64"])

    # 🔒 Save feature schema (CRITICAL for prediction)
    joblib.dump(X.columns.tolist(), "models/flight_features.pkl")

    print("Training with features:")
    print(X.columns.tolist())
    print("Total features:", X.shape[1])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Models
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01),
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

    # Train all models
    results = {}
    trained_models = {}

    for name, model in models.items():
        rmse, trained_model = train_and_log(
            model, name, X_train, X_test, y_train, y_test
        )
        results[name] = rmse
        trained_models[name] = trained_model

    # Compare models
    print("\nFINAL MODEL COMPARISON")
    print("-" * 45)
    for name, rmse in results.items():
        print(f"{name:20s} RMSE: {rmse:.4f}")

    # Best model
    best_model_name = min(results, key=results.get)
    best_model = trained_models[best_model_name]
    best_rmse = results[best_model_name]

    print("\nBEST FLIGHT MODEL")
    print(f"Model : {best_model_name}")
    print(f"RMSE  : {best_rmse:.4f}")

    # Save best model
    joblib.dump(best_model, "models/best_flight_model2.pkl")
    print("Best flight model saved successfully")


# =========================
# Run
# =========================
if __name__ == "__main__":
    main()
