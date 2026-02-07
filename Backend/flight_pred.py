import pandas as pd
import joblib
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ML.data_preprocessing import preprocess_flights
from ML.feature_engineering import flight_features


# =========================
# Paths
# =========================
MODEL_PATH = "models/best_flight_model.pkl"
FEATURES_PATH = "models/flight_features.pkl"
FLIGHTS_PATH = "Data/flights.csv"
DISTANCE_PATH = "Data/city_distance.csv"
PRICE_SCALER_PATH = "models/flight_price_scaler.pkl"



# =========================
# Load model & schema
# =========================
model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)
price_scaler = joblib.load(PRICE_SCALER_PATH)

# =========================
# Distance Lookup
# =========================
def get_distance(from_city, to_city):
    df = pd.read_csv(DISTANCE_PATH)

    row = df[(df["from_city"] == from_city) & (df["to_city"] == to_city)]

    if row.empty:
        raise ValueError("Distance not found for this route")

    return float(row["distance"].values[0])


# =========================
# Flight Price Prediction
# =========================
def predict_flight_price_from_raw_input(
    from_city: str, to_city: str, flight_type: str, agency: str
):
    """
    RAW USER INPUT:
    - from_city
    - to_city
    - flight_type
    - agency
    """

    # 1️⃣ Get distance automatically
    distance = get_distance(from_city, to_city)

    # 2️⃣ Load full dataset (for consistent encoding)
    df_raw = pd.read_csv(FLIGHTS_PATH)

    # 3️⃣ Create user input row
    user_input = pd.DataFrame(
        [
            {
                "from": from_city,
                "to": to_city,
                "flightType": flight_type,
                "agency": agency,
                "distance": distance,
            }
        ]
    )

    # 4️⃣ Append to dataset (safe encoding)
    df_combined = pd.concat([df_raw, user_input], ignore_index=True)

    # 5️⃣ Preprocess + feature engineering
    df_processed = preprocess_flights(df_combined)
    df_processed = flight_features(df_processed)

    # 6️⃣ Extract user row
    user_row = df_processed.iloc[[-1]]

    # 7️⃣ Prepare model input
    X = user_row[feature_names]

    # 8️⃣ Predict flight price
    predicted_price = model.predict(X)[0]
    
    # Inverse scale to get REAL price
    real_price = price_scaler.inverse_transform(
    [[predicted_price]])[0][0]


    return round(float(real_price), 2)


# =========================
# USER TEST
# =========================
if __name__ == "__main__":

    price = predict_flight_price_from_raw_input(
        from_city="Brasilia (DF)",
        to_city="Florianopolis (SC)",
        flight_type="premium",
        agency="CloudFy",
    )

    print("\nPredicted Flight Price:")
    print(price)
