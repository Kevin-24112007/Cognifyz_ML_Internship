import pandas as pd

def load_and_preprocess_data(file_path):
    """
    Load the restaurant dataset and perform basic cleaning.
    """

    df = pd.read_csv(file_path)
    print("Original dataset shape: ", df.shape)

    df_clean = df[df["Aggregate rating"] > 0].copy()

    #handle missing cuisine values
    df_clean["Cuisines"] = df_clean["Cuisines"].fillna("Unknown")

    print("Cleaned dataset shape: ", df_clean.shape)
    print("Remaining missing values: ", df_clean.isnull().sum().sum())

    features = [
        "Country Code",
        "City",
        "Cuisines",
        "Average Cost for two",
        "Price range",
        "Has Table booking",
        "Has Online delivery",
        "Votes"
    ]

    target = "Aggregate rating"

    X = df_clean[features]
    y = df_clean[target]

    return df_clean, X, y