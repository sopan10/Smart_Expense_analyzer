from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_DIR / "data" / "processed" / "expenses.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "expense_model.joblib"


def train_model():
    """Train and evaluate an expense prediction model."""

    # Check whether the expense dataset exists.
    if not DATA_FILE.exists():
        print("No expense data found.")
        print(f"Expected dataset location: {DATA_FILE}")
        print("Add expenses to the dataset before training.")
        return

    # Load the expense dataset.
    data = pd.read_csv(DATA_FILE)

    # Check required columns.
    required = ["Date", "Amount", "Category", "Payment Method"]
    missing = [column for column in required if column not in data.columns]

    if missing:
        print(f"Missing required columns: {missing}")
        print(f"Available columns: {list(data.columns)}")
        return

    # Clean and validate the data.
    data["Date"] = pd.to_datetime(
        data["Date"].astype(str).str.strip(),
        format="mixed",
        errors="coerce"
    )

    data["Amount"] = pd.to_numeric(
        data["Amount"],
        errors="coerce"
    )

    # Remove invalid records.
    data = data.dropna(subset=required).copy()
    data = data[data["Amount"] > 0].copy()

    # Remove records with empty category or payment method.
    data["Category"] = data["Category"].astype(str).str.strip()
    data["Payment Method"] = (
        data["Payment Method"].astype(str).str.strip()
    )

    data = data[
        (data["Category"] != "")
        & (data["Payment Method"] != "")
    ].copy()

    # Derive the day of the week from the date.
    data["Day"] = data["Date"].dt.day_name()

    print(f"Valid expense records available: {len(data)}")

    # Require enough data to train and evaluate the model.
    if len(data) < 10:
        print("Add at least 10 valid expense records before training.")
        print("For more meaningful evaluation, aim for 50 or more.")
        return

    # Select input features and target.
    features = ["Category", "Payment Method", "Day"]
    X = data[features]
    y = data["Amount"]

    # Split data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Convert categorical features into numerical values.
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                features
            )
        ]
    )

    # Create the machine learning pipeline.
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42
                )
            )
        ]
    )

    # Train the model.
    model.fit(X_train, y_train)

    # Evaluate the model on the test dataset.
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    # Save the trained model.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    # Display the results.
    print("\nModel training completed successfully!")
    print(f"Total valid records: {len(data)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Mean Absolute Error (MAE): Rs. {mae:.2f}")
    print(f"Saved model to: {MODEL_FILE}")


if __name__ == "__main__":
    train_model()
