import pandas as pd


def load_data():
    users = pd.read_csv("Data/users.csv")
    flights = pd.read_csv("Data/flights.csv")
    hotels = pd.read_csv("Data/hotels.csv")

    return users, flights, hotels
