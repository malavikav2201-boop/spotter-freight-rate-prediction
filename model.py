
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


BASE = Path(__file__).parent
DATA = BASE / "data"

RANDOM_STATE = 42

# Features available in training, validation and December data.
FEATURES = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
]

TARGET = "posted_rate"


def prepare_data(df):
    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError("Invalid or missing dates found.")

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.dayofweek

    df = df.drop(columns=["date"])

    return df[FEATURES[:-1] + [
        "year", "month", "day", "weekday"
    ]]


def build_model(model_type):

    categorical = ["pickup", "delivery", "equipment"]

    numerical = [
        "distance",
        "weight",
        "year",
        "month",
        "day",
        "weekday",
    ]

    preprocessor = ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numerical,
        ),
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]),
            categorical,
        ),
    ])

    if model_type == "RandomForest":
        regressor = RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    else:
        regressor = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


def main():

    print("Loading datasets...")

    train = pd.read_csv(DATA / "train_test.csv")
    validation = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(
        DATA / "validation_predictions_template.csv"
    )
    december = pd.read_csv(
        DATA / "december_chart_inputs.csv"
    )

    # Check required columns.
    for column in FEATURES + [TARGET]:
        if column not in train.columns:
            raise ValueError(f"Missing training column: {column}")

    # Check target.
    if train[TARGET].isna().any():
        raise ValueError("Training target contains missing values.")

    # Prepare features.
    train["date"] = pd.to_datetime(train["date"])
    validation["date"] = pd.to_datetime(validation["date"])
    december["date"] = pd.to_datetime(december["date"])

    # Report data-quality issues.
    print("\nData quality:")
    print("Negative training weights:",
          (train["weight"] < 0).sum())
    print("Missing training weights:",
          train["weight"].isna().sum())
    print("Missing market index:",
          train["market_index"].isna().sum())

    # Chronological split:
    # January-August for training.
    # September-October for validation.
    training_mask = (
        train["date"] < "2025-09-01"
    )

    validation_mask = (
        (train["date"] >= "2025-09-01")
        & (train["date"] < "2025-11-01")
    )

    train_part = train.loc[training_mask].copy()
    valid_part = train.loc[validation_mask].copy()

    if len(train_part) == 0 or len(valid_part) == 0:
        raise ValueError("Chronological split is empty.")

    X_train = prepare_data(train_part)
    y_train = train_part[TARGET]

    X_valid = prepare_data(valid_part)
    y_valid = valid_part[TARGET]

    print("\nChronological validation:")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_valid))

    # Compare two models.
    results = []

    for model_name in ["RandomForest", "ExtraTrees"]:

        print(f"\nTraining {model_name}...")

        candidate = build_model(model_name)

        candidate.fit(X_train, y_train)

        valid_predictions = candidate.predict(X_valid)

        mae = mean_absolute_error(
            y_valid, valid_predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_valid, valid_predictions)
        )

        results.append({
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
        })

        print(f"{model_name} MAE: {mae:.2f}")
        print(f"{model_name} RMSE: {rmse:.2f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        BASE / "model_comparison.csv",
        index=False,
    )

    # Select the model with the lowest validation MAE.
    best_name = results_df.sort_values(
        "MAE"
    ).iloc[0]["model"]

    print("\nSelected model:", best_name)

    # Retrain selected model using all training data.
    X_all = prepare_data(train)
    y_all = train[TARGET]

    final_model = build_model(best_name)

    print("\nTraining final model on all 48,000 rows...")

    final_model.fit(X_all, y_all)

    # Generate validation predictions.
    X_validation = prepare_data(validation)

    predictions = final_model.predict(X_validation)

    prediction_df = pd.DataFrame({
        "load_id": validation["load_id"].astype(str),
        "predicted_rate": predictions,
    })

    # Match predictions to the official template by load_id.
    template["load_id"] = template["load_id"].astype(str)

    if template["load_id"].duplicated().any():
        raise ValueError("Duplicate IDs in prediction template.")

    if set(template["load_id"]) != set(
        prediction_df["load_id"]
    ):
        raise ValueError("Validation IDs do not match template.")

    output = template[["load_id"]].merge(
        prediction_df,
        on="load_id",
        how="left",
        validate="one_to_one",
    )

    if output["predicted_rate"].isna().any():
        raise ValueError("Missing validation predictions.")

    if (output["predicted_rate"] <= 0).any():
        raise ValueError("Non-positive validation predictions.")

    output.to_csv(
        BASE / "validation_predictions.csv",
        index=False,
    )

    print("\nValidation predictions saved.")

    # Generate December predictions.
    X_december = prepare_data(december)

    december["predicted_rate"] = final_model.predict(
        X_december
    )

    if (
        december["predicted_rate"].isna().any()
        or (december["predicted_rate"] <= 0).any()
    ):
        raise ValueError("Invalid December predictions.")

    december.to_csv(
        DATA / "december_chart_inputs.csv",
        index=False,
    )

    print("December predictions saved.")

    print("\nAll model tasks completed successfully!")
    print(results_df)


if __name__ == "__main__":
    main()
