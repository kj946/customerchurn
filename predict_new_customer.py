"""Predict churn for new raw customer records."""

from pathlib import Path

import joblib
import pandas as pd


MODEL_FILE = Path("best_churn_model.pkl")
INPUT_FILE = Path("new_customers.csv")
OUTPUT_FILE = Path("new_customer_predictions.csv")


def main() -> None:
    """Load the saved model pipeline and predict churn for new customers."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {MODEL_FILE}. Run python churn_analysis.py first."
        )
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Could not find {INPUT_FILE}.")

    model = joblib.load(MODEL_FILE)
    new_customers = pd.read_csv(INPUT_FILE)
    output = new_customers.copy()

    if "TotalCharges" in new_customers.columns:
        new_customers["TotalCharges"] = pd.to_numeric(
            new_customers["TotalCharges"],
            errors="coerce",
        )

    customer_ids = None
    if "customerID" in new_customers.columns:
        customer_ids = new_customers["customerID"]
        new_customers = new_customers.drop(columns=["customerID"])

    if "Churn" in new_customers.columns:
        new_customers = new_customers.drop(columns=["Churn"])

    predictions = model.predict(new_customers)
    output["Predicted_Churn"] = [
        "Churn" if prediction == 1 else "No Churn" for prediction in predictions
    ]

    if hasattr(model, "predict_proba"):
        output["Churn_Probability"] = model.predict_proba(new_customers)[:, 1]

    if customer_ids is not None and "customerID" not in output.columns:
        output.insert(0, "customerID", customer_ids)

    output.to_csv(OUTPUT_FILE, index=False)
    print(output.to_string(index=False))
    print(f"\nPredictions saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
