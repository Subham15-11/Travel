import joblib
import numpy as np

# =========================
# Load model & schema
# =========================
model = joblib.load("../models/best_hotel_model.pkl")
feature_names = joblib.load("../models/hotel_features.pkl")

print("Model expects", model.n_features_in_, "features")
print("Feature order:", feature_names)


# =========================
# Predict function
# =========================
def predict_hotel(input_data: dict):
    """
    input_data must contain ALL keys present in hotel_features.pkl
    """
    X = np.array([[input_data[f] for f in feature_names]])
    return float(model.predict(X)[0])


# =========================
# Test
# =========================
if __name__ == "__main__":

    sample_input = {
        "travelCode": 2,
        "userCode": 12,
        "name": 4,
        "place": 3,
        "days": 0.5,
        "price": 0.6,
        "cost_per_day": 0.7,
        "stay_value": 0.4,
    }

    prediction = predict_hotel(sample_input)
    print("🏨 Predicted Hotel Total Cost:", prediction)
