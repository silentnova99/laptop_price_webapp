import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

from feature_utils import prepare_features


PRIMARY_DATA_PATH = Path("laptop_price1_2026.csv")
FALLBACK_DATA_PATH = Path("laptop_price1.csv")
MODEL_PATH = "model.pkl"

DATA_PATH = PRIMARY_DATA_PATH if PRIMARY_DATA_PATH.exists() else FALLBACK_DATA_PATH


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {os.path.abspath(DATA_PATH)}. "
            "Place laptop_price1.csv next to this script."
        )

    # Use a forgiving encoding because the dataset may not be UTF-8
    df = pd.read_csv(DATA_PATH, encoding="latin1")


    if "Ram" not in df.columns or "Weight" not in df.columns or "Memory" not in df.columns:
        raise ValueError("Expected columns Ram, Weight, Memory are missing from dataset.")

    if "Price_euros" not in df.columns:
        raise ValueError("Expected target column Price_euros is missing from dataset.")

    for c in ["Company", "TypeName", "Cpu", "Gpu"]:
        if c not in df.columns:
            raise ValueError(f"Expected feature column '{c}' is missing from dataset.")

    # Derive cleaned/category features for more general and stable predictions.
    features = prepare_features(df)
    X = features.copy()
    y = pd.to_numeric(df["Price_euros"], errors="coerce").copy()

    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_cols = ["Company", "TypeName", "CpuFamily", "GpuFamily", "StorageType"]
    numeric_cols = ["Ram", "Memory", "Weight"]

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_cols),
            ("num", numeric_transformer, numeric_cols),
        ]
    )

    model = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)

    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"R2 Score: {r2:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    print(f"Model saved to {os.path.abspath(MODEL_PATH)}")


if __name__ == "__main__":
    main()

