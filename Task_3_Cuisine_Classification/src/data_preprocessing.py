import pandas as pd

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)

    #first cuisine listed for each restaurant
    primary_cuisine = df["Cuisines"].dropna().apply(
        lambda cuisine: cuisine.split(",")[0].strip()
    )

    df_classification = df.loc[primary_cuisine.index].copy()
    df_classification["Primary Cuisine"] = primary_cuisine

    cuisine_counts = primary_cuisine.value_counts()

    df_classification["Primary Cuisine"] = (
        df_classification["Primary Cuisine"].where(
            df_classification["Primary Cuisine"].map(cuisine_counts) >= 10,
            "Other"
        )
    )

    numerical_features = [
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes"
    ]
    categorical_features = [
        "Country Code",
        "City",
        "Currency",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Switch to order menu"
    ]

    X = df_classification[
        numerical_features + categorical_features
    ]

    y = df_classification["Primary Cuisine"]

    return (
        df_classification,
        X,
        y,
        numerical_features,
        categorical_features
    )