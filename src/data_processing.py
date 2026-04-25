import pandas as pd

COLS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

def load_adult_dataset(train_path: str, test_path: str) -> pd.DataFrame:
    train_df = pd.read_csv(
        train_path,
        header=None,
        names=COLS,
        na_values="?",
        skipinitialspace=True
    )

    test_df = pd.read_csv(
        test_path,
        header=0,
        names=COLS,
        na_values="?",
        skipinitialspace=True,
        comment="|"
    )

    df = pd.concat([train_df, test_df], ignore_index=True)

    # Clean target labels (remove trailing '.' in test dataset)
    df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()

    return df

def split_features_target(df: pd.DataFrame):
    X = df.drop("income", axis=1)
    y = df["income"]
    return X, y