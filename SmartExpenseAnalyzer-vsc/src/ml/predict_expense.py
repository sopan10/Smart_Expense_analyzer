
from pathlib import Path

import joblib
import pandas as pd


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT_DIR / "models" / "expense_model.joblib"


def predict_expense():
    """Predict an expense amount using the saved ML model."""

    if not MODEL_FILE.exists():
        print("Trained model not found.")
        print("Run: python src\\ml\\train_model.py")
        return

    # Load the saved model
    model = joblib.load(MODEL_FILE)

    # Get expense details from the user
    category = input(
        "Enter category (e.g., Food, Travel, Shopping): "
    ).strip()

    payment_method = input(
        "Enter payment method (e.g., Cash, UPI, Card): "
    ).strip()

    day = input(
        "Enter day (e.g., Monday, Tuesday, Friday): "
    ).strip().capitalize()

    if not category or not payment_method or not day:
        print("Please enter all three details.")
        return

    # Prepare input in the same format used during training
    new_expense = pd.DataFrame(
        [{
            "Category": category,
            "Payment Method": payment_method,
            "Day": day
        }]
    )

    # Generate prediction
    predicted_amount = model.predict(new_expense)[0]

    print("\n--- Expense Prediction ---")
    print(f"Category: {category}")
    print(f"Payment Method: {payment_method}")
    print(f"Day: {day}")
    print(f"Predicted expense: Rs. {predicted_amount:.2f}")


if __name__ == "__main__":
    predict_expense()
