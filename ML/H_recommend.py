import pandas as pd
import joblib

from data_preprocessing import preprocess_hotels
from feature_engineering import hotel_features


# =========================
# Load trained model & schema
# =========================
MODEL_PATH = "models/best_hotel_model2.pkl"
FEATURES_PATH = "models/hotel_features.pkl"
DATA_PATH = "data/hotels.csv"

model = joblib.load(MODEL_PATH)
feature_names = joblib.load(FEATURES_PATH)


def recommend_hotels_from_raw_input(
    place: str,
    days: int,
    budget: float,
    top_k: int = 5
):
    """
    User provides RAW input:
    - place  : city
    - days   : stay duration
    - budget : max price per day
    """

    # 1️⃣ Load dataset
    df_raw = pd.read_csv(DATA_PATH)

    # 2️⃣ RAW filtering
    df_raw = df_raw[
        (df_raw["place"].str.lower() == place.lower()) &
        (df_raw["price"] <= budget) &
        (df_raw["days"] >= days)
    ]

    if df_raw.empty:
        return "No hotels found matching your criteria"

    # 3️⃣ Preprocessing + features
    df = preprocess_hotels(df_raw.copy())
    df = hotel_features(df)

    # 4️⃣ Prepare model input
    X = df[feature_names]

    # 5️⃣ Predict (INTERNAL USE ONLY)
    df["predicted_score"] = model.predict(X)

    # 6️⃣ Attach RAW hotel info
    df["hotel_name"] = df_raw["name"].values
    df["place"] = df_raw["place"].values
    df["hotel_price"] = df_raw["price"].values

    # 7️⃣ Unique hotels (best ML score per hotel)
    df_unique = (
        df.groupby(["hotel_name", "place"], as_index=False)
        .agg({
            "predicted_score": "min",
            "hotel_price": "min"
        })
        .sort_values(by="predicted_score", ascending=True)
    )

    # 8️⃣ FINAL OUTPUT → name, place, ORIGINAL hotel price
    result = df_unique[["hotel_name", "place", "hotel_price"]]

    return result.head(top_k).reset_index(drop=True)


# =========================
# USER SIMULATION
# =========================
if __name__ == "__main__":

    user_place = "Natal (RN)"
    user_days = 2
    user_budget = 500
    top_k = 5

    recommendations = recommend_hotels_from_raw_input(
        place=user_place,
        days=user_days,
        budget=user_budget,
        top_k=top_k
    )

    print("\n🏨 Recommended Hotels:\n")
    print(recommendations)
