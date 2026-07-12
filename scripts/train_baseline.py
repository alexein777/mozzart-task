from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from churn_prediction.config import load_config



def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Train a quick baseline churn model")
    parser.add_argument("--csv", required=True, help="Path to dataset CSV")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column (defaults to TARGET_COLUMN from .env)",
    )
    return parser



def main() -> None:
    args = build_parser().parse_args()
    config = load_config()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    target_col = args.target or config.target_column
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {csv_path}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=config.random_state)),
        ]
    )

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=config.random_state,
        stratify=y,
    )

    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, y_proba)
    print(f"Validation ROC-AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
