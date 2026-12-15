import pandas as pd

def load_and_preprocess_data(file_path):
    #load dataset
    df = pd.read_csv(file_path)

    print("Original dataset shape:", df.shape)

    #missing cuisine values
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")

    #restaurants without ratings
    df_clean = df[df["Aggregate rating"] > 0].copy()

    df_clean = df_clean.reset_index(drop=True)

    print("Cleaned dataset shape:", df_clean.shape)
    print("Remaining missing values:", df_clean.isnull().sum().sum())

    return df_clean