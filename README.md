# Telco Customer Churn Prediction

This project trains and compares customer churn prediction models using the Telco Customer Churn dataset. It is designed to stay simple enough for a classroom project while still producing useful report and presentation outputs.

## Files

- `churn_analysis.py` - trains, evaluates, compares feature strategies, saves the best model
- `predict_new_customer.py` - loads the saved model and predicts churn for new raw customers
- `Telco-Customer-Churn.csv` - training dataset
- `new_customers.csv` - sample raw customers for prediction
- `requirements.txt` - dependencies
- `figures/` - generated charts

## Setup

```bash
pip install -r requirements.txt
```

## Train and Evaluate

Run:

```bash
python churn_analysis.py
```

The training script:

- loads `Telco-Customer-Churn.csv`
- drops `customerID`
- converts `TotalCharges` to numeric
- converts `Churn` from `Yes`/`No` to `1`/`0`
- uses a stratified train/test split with `random_state=42`
- preprocesses numeric features with median imputation and standard scaling
- preprocesses categorical features with most-frequent imputation and one-hot encoding
- compares feature selection strategies:
  - all features
  - Random Forest top 10 transformed features
  - Random Forest top 15 transformed features
  - SelectKBest top 15 transformed features
- compares models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Gradient Boosting
- chooses the best model by F1-score

## Training Outputs

After training, the project saves:

- `model_feature_comparison.csv` - full model and feature strategy comparison table
- `best_churn_model.pkl` - saved best scikit-learn pipeline
- `best_features.txt` - selected transformed feature names for the best model
- `results_summary.txt` - presentation-ready updated summary
- `figures/model_comparison_chart.png`
- `figures/feature_importance_chart.png`
- `figures/best_model_confusion_matrix.png`
- `figures/churn_distribution.png`

## Predict New Raw Customers

After running training, edit or replace `new_customers.csv` with raw customer rows using the same feature columns as the training data, excluding `customerID` and `Churn`.

Run:

```bash
python predict_new_customer.py
```

The prediction script:

- loads `best_churn_model.pkl`
- reads `new_customers.csv`
- converts `TotalCharges` to numeric
- applies the saved preprocessing and feature selection pipeline automatically
- outputs `Churn` or `No Churn`
- saves predictions to `new_customer_predictions.csv`

## Why F1-Score Is Used

Accuracy alone can look good when most customers do not churn. F1-score is more useful for churn prediction because it balances precision and recall. Recall helps identify customers who may actually leave, while precision helps avoid wasting retention effort on customers who are unlikely to churn.
