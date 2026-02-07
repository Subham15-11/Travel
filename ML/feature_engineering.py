def flight_features(df):
    # Cost efficiency
    df["price_per_km"] = df["price"] / (df["distance"] + 0.01)

    # Travel efficiency
    df["speed_factor"] = df["distance"] / (df["time"] + 0.01)

    return df


def hotel_features(df):
    # Average cost per day
    df["cost_per_day"] = df["total"] / (df["days"] + 0.01)

    # Value score for stay
    df["stay_value"] = df["days"] / (df["price"] + 0.01)

    return df
