"""Train and compare churn prediction models for the Telco dataset."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATA_FILE = Path("Telco-Customer-Churn.csv")
FIGURES_DIR = Path("figures")
SUMMARY_FILE = Path("results_summary.txt")
COMPARISON_FILE = Path("model_feature_comparison.csv")
BEST_MODEL_FILE = Path("best_churn_model.pkl")
BEST_FEATURES_FILE = Path("best_features.txt")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a OneHotEncoder compatible with older and newer scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_data() -> pd.DataFrame:
    """Load and clean the Telco churn dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE}. Place Telco-Customer-Churn.csv in the project root."
        )

    df = pd.read_csv(DATA_FILE)
    required_columns = {"Churn", "TotalCharges"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required column(s): "
            + ", ".join(sorted(missing_columns))
        )

    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges", "Churn"])

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)
    return df


def save_current_figure(filename: str) -> None:
    """Save the active matplotlib figure with consistent formatting."""
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Preprocess numeric and categorical columns."""
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
    categorical_features = X.select_dtypes(include=["object", "string", "category", "bool"]).columns

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def get_models() -> dict[str, object]:
    """Return fresh model objects for each comparison run."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def get_feature_selectors() -> dict[str, object | str]:
    """Return feature selection strategies to compare."""
    rf_for_selection = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return {
        "All Features": "passthrough",
        "RF Top 10 Features": SelectFromModel(
            estimator=rf_for_selection,
            threshold=-np.inf,
            max_features=10,
        ),
        "RF Top 15 Features": SelectFromModel(
            estimator=RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            threshold=-np.inf,
            max_features=15,
        ),
        "SelectKBest Top 15": SelectKBest(score_func=f_classif, k=15),
    }


def perform_eda(df: pd.DataFrame) -> None:
    """Print basic EDA and save the churn distribution chart."""
    print("\n=== Basic EDA ===")
    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn data types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isna().sum().sort_values(ascending=False))
    print("\nChurn distribution:")
    print(df["Churn"].value_counts().rename(index={0: "No Churn", 1: "Churn"}))
    print("\nNumeric summary:")
    print(df.describe())

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False)
    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Churn")
    ax.set_ylabel("Number of Customers")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"])
    save_current_figure("churn_distribution.png")


def evaluate_pipeline(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    feature_strategy: str,
) -> dict[str, object]:
    """Evaluate a fitted model pipeline and return comparison metrics."""
    y_pred = pipeline.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n--- {model_name} | {feature_strategy} ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("\nClassification report:")
    print(report)

    return {
        "Feature Strategy": feature_strategy,
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "Confusion Matrix": cm.tolist(),
        "Classification Report": report,
    }


def train_and_compare(df: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame, pd.Series]:
    """Train every model and feature strategy combination."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    results = []
    fitted_pipelines = {}

    print("\n=== Model and Feature Selection Comparison ===")
    for feature_strategy, selector in get_feature_selectors().items():
        for model_name, model in get_models().items():
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(X_train)),
                    ("selector", selector),
                    ("model", model),
                ]
            )
            pipeline.fit(X_train, y_train)
            results.append(
                evaluate_pipeline(
                    pipeline,
                    X_test,
                    y_test,
                    model_name,
                    feature_strategy,
                )
            )
            fitted_pipelines[(feature_strategy, model_name)] = pipeline

    results_df = pd.DataFrame(results).sort_values(
        by=["F1-Score", "Recall", "Precision", "Accuracy"],
        ascending=False,
    )
    results_df.to_csv(COMPARISON_FILE, index=False)

    best_row = results_df.iloc[0]
    best_key = (best_row["Feature Strategy"], best_row["Model"])
    best_pipeline = fitted_pipelines[best_key]

    print("\n=== Comparison Table Sorted by F1-Score ===")
    display_columns = ["Feature Strategy", "Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    print(results_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest combination by F1-score: {best_row['Model']} with {best_row['Feature Strategy']}")

    return results_df, best_pipeline, X_test, y_test


def get_selected_feature_names(pipeline: Pipeline) -> list[str]:
    """Return the transformed feature names used by the final model."""
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = np.array(preprocessor.get_feature_names_out())
    selector = pipeline.named_steps["selector"]

    if selector == "passthrough":
        return feature_names.tolist()

    support_mask = selector.get_support()
    return feature_names[support_mask].tolist()


def get_model_importance(pipeline: Pipeline, selected_features: list[str]) -> pd.DataFrame:
    """Return feature importance or absolute coefficient values when available."""
    model = pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
        importance_name = "Importance"
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_[0])
        importance_name = "Absolute Coefficient"
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": selected_features, "Importance": importance})
        .sort_values("Importance", ascending=False)
        .rename(columns={"Importance": importance_name})
    )


def save_model_comparison_chart(results_df: pd.DataFrame) -> None:
    """Save chart comparing the best F1-score for each model."""
    best_per_model = (
        results_df.sort_values("F1-Score", ascending=False)
        .groupby("Model", as_index=False)
        .first()
        .sort_values("F1-Score", ascending=False)
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=best_per_model, x="Model", y="F1-Score", hue="Feature Strategy")
    plt.title("Best F1-Score by Model")
    plt.xlabel("Model")
    plt.ylabel("F1-Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.legend(title="Feature Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_figure("model_comparison_chart.png")


def save_feature_importance_chart(importance_df: pd.DataFrame) -> None:
    """Save a top-feature chart for the best model."""
    if importance_df.empty:
        return

    value_column = importance_df.columns[1]
    top_features = importance_df.head(15).iloc[::-1]
    plt.figure(figsize=(9, 6))
    sns.barplot(
        data=top_features,
        x=value_column,
        y="Feature",
        hue="Feature",
        palette="viridis",
        legend=False,
    )
    plt.title("Top Features for Best Model")
    plt.xlabel(value_column)
    plt.ylabel("Feature")
    save_current_figure("feature_importance_chart.png")


def save_best_confusion_matrix(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Save confusion matrix chart for the best model."""
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )
    plt.title("Confusion Matrix - Best Model")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_current_figure("best_model_confusion_matrix.png")


def save_outputs(
    results_df: pd.DataFrame,
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    df: pd.DataFrame,
) -> None:
    """Save model, feature list, charts, and summary artifacts."""
    best_row = results_df.iloc[0]
    selected_features = get_selected_feature_names(best_pipeline)
    importance_df = get_model_importance(best_pipeline, selected_features)

    joblib.dump(best_pipeline, BEST_MODEL_FILE)
    BEST_FEATURES_FILE.write_text("\n".join(selected_features), encoding="utf-8")

    save_model_comparison_chart(results_df)
    save_feature_importance_chart(importance_df)
    save_best_confusion_matrix(best_pipeline, X_test, y_test)

    comparison_text = results_df[
        ["Feature Strategy", "Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}")

    top_features_text = (
        importance_df.head(10).to_string(index=False, float_format=lambda value: f"{value:.4f}")
        if not importance_df.empty
        else "Feature importance is not available for this best model."
    )

    summary = f"""Telco Customer Churn Prediction - Updated Results Summary

Dataset Overview
- Rows analyzed: {len(df):,}
- Raw features used before preprocessing: {df.shape[1] - 1}
- Overall churn rate: {df["Churn"].mean():.1%}
- Train/test split: {int((1 - TEST_SIZE) * 100)}% training, {int(TEST_SIZE * 100)}% testing, stratified, random_state={RANDOM_STATE}

Why F1-Score Matters
- Churn prediction needs a balance between precision and recall.
- Recall matters because missed churners are customers the business may fail to retain.
- Precision matters because retention campaigns cost time and money.
- F1-score balances both, so the best model is selected by F1-score instead of accuracy alone.

Best Model
- Model: {best_row["Model"]}
- Feature strategy: {best_row["Feature Strategy"]}
- Accuracy: {best_row["Accuracy"]:.4f}
- Precision: {best_row["Precision"]:.4f}
- Recall: {best_row["Recall"]:.4f}
- F1-score: {best_row["F1-Score"]:.4f}
- Selected transformed features: {len(selected_features)}

Model and Feature Strategy Comparison
{comparison_text}

Top Features for Best Model
{top_features_text}

Saved Files
- {COMPARISON_FILE}
- {BEST_MODEL_FILE}
- {BEST_FEATURES_FILE}
- figures/model_comparison_chart.png
- figures/feature_importance_chart.png
- figures/best_model_confusion_matrix.png
- figures/churn_distribution.png

Presentation Notes
- The project compares all features, Random Forest top-10 features, Random Forest top-15 features, and SelectKBest top-15 features.
- Each feature strategy is tested with Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting.
- The saved best_churn_model.pkl file is a complete pipeline, so raw new customer rows can be passed directly into it.
"""

    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    print(f"\nSaved comparison table to {COMPARISON_FILE}")
    print(f"Saved best model pipeline to {BEST_MODEL_FILE}")
    print(f"Saved best feature names to {BEST_FEATURES_FILE}")
    print(f"Saved updated presentation summary to {SUMMARY_FILE}")
    print(f"Charts saved in {FIGURES_DIR}/")


def main() -> None:
    """Run the full training, feature selection, evaluation, and saving workflow."""
    df = load_data()
    perform_eda(df)
    results_df, best_pipeline, X_test, y_test = train_and_compare(df)
    save_outputs(results_df, best_pipeline, X_test, y_test, df)


if __name__ == "__main__":
    main()
