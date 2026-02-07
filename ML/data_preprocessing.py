import joblib
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def preprocess_flights(df):
    df = df.dropna().copy()

    # Encode categorical columns
    le = LabelEncoder()
    df["from"] = le.fit_transform(df["from"])
    df["to"] = le.fit_transform(df["to"])
    df["flightType"] = le.fit_transform(df["flightType"])
    df["agency"] = le.fit_transform(df["agency"])

    # Normalize numerical columns
    scaler = MinMaxScaler()
    df[["time", "distance"]] = scaler.fit_transform(
        df[["time", "distance"]]
    )
    
    price_scaler = MinMaxScaler()
    df["price"] = price_scaler.fit_transform(df[["price"]])
    
    joblib.dump(price_scaler, "models/flight_price_scaler.pkl")

    return df


def preprocess_hotels(df):
    df = df.dropna().copy()

    # Encode categorical columns
    le = LabelEncoder()
    df["name"] = le.fit_transform(df["name"])
    df["place"] = le.fit_transform(df["place"])

    # Normalize numerical columns
    scaler = MinMaxScaler()
    df[["days", "price", "total"]] = scaler.fit_transform(
        df[["days", "price", "total"]]
    )

    return df


