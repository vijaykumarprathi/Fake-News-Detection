"""
Model training pipeline for the Fake News Detection System.

Workflow:
1. Load and clean Fake.csv and True.csv from `dataset/` using Pandas.
2. Split into 80% training and 20% testing sets with stratification.
3. Build a Scikit-learn Pipeline combining `TfidfVectorizer` and `LogisticRegression`
   so TF-IDF is fit strictly on training data (preventing data leakage).
4. Evaluate training and testing performance (accuracy, precision, recall, F1-score,
   classification report, and confusion matrix).
5. Save the complete trained pipeline to `model/fake_news_model.pkl` using `joblib`.
"""

from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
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

# Project directory paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "fake_news_model.pkl"

# Class labels: 0 -> Fake news, 1 -> Real news
LABEL_FAKE = 0
LABEL_REAL = 1
TARGET_NAMES = ["Fake (0)", "Real (1)"]
REQUIRED_TEXT_COLUMNS = ("title", "text")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def _read_and_label_csv(csv_path: Path, label: int) -> pd.DataFrame:
    """Read a single news CSV file, validate text columns, and attach its class label."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_TEXT_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"{csv_path.name} is missing required columns: {missing_cols}")

    subset = df[list(REQUIRED_TEXT_COLUMNS)].copy()
    subset["label"] = label
    return subset


def load_dataset(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Load, clean, and combine Fake.csv and True.csv into a unified DataFrame."""
    fake_df = _read_and_label_csv(dataset_dir / "Fake.csv", LABEL_FAKE)
    true_df = _read_and_label_csv(dataset_dir / "True.csv", LABEL_REAL)

    combined = pd.concat([fake_df, true_df], ignore_index=True)
    for col in REQUIRED_TEXT_COLUMNS:
        combined[col] = combined[col].fillna("").astype(str).str.strip()

    # Drop rows with empty article body text and deduplicate identical (title, text) pairs
    combined = combined[combined["text"].ne("")]
    combined = combined.drop_duplicates(subset=["title", "text"]).reset_index(drop=True)

    if combined.empty:
        raise ValueError("No valid non-empty news records remain after cleaning.")
    if combined["label"].nunique() < 2:
        raise ValueError("Dataset must contain both Fake and Real classes for training.")

    # Combine headline and body text as the modeling input feature
    combined["content"] = (combined["title"] + " " + combined["text"]).str.strip()
    return combined[["title", "text", "content", "label"]]


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_df=0.7,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _compute_metrics(y_true, y_pred) -> dict:
    """Compute classification metrics for a prediction set."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "report": classification_report(
            y_true, y_pred, target_names=TARGET_NAMES, digits=4
        ),
    }


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Split data (80/20 stratified), fit pipeline on train only, and evaluate."""
    X = df["content"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Pipeline fits TfidfVectorizer strictly on X_train to prevent data leakage
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    results = {
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "train_distribution": y_train.value_counts().to_dict(),
        "test_distribution": y_test.value_counts().to_dict(),
        "vocab_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "train": _compute_metrics(y_train, y_train_pred),
        "test": _compute_metrics(y_test, y_test_pred),
    }
    return pipeline, results


def save_pipeline(pipeline: Pipeline, model_path: Path = MODEL_PATH) -> Path:
    """Persist the complete trained pipeline to disk using joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return model_path


def print_results(results: dict, saved_path: Path) -> None:
    """Display training and testing evaluation results clearly."""
    train_metrics = results["train"]
    test_metrics = results["test"]
    cm = test_metrics["confusion_matrix"]

    print("\n=== Dataset Split Summary (80% Train / 20% Test, Stratified) ===")
    print(f"Total cleaned samples: {results['total_samples']}")
    print(f"Training samples:      {results['train_samples']} | Class counts: {results['train_distribution']}")
    print(f"Testing samples:       {results['test_samples']} | Class counts: {results['test_distribution']}")
    print(f"TF-IDF vocabulary size (fit on train only): {results['vocab_size']}")

    print("\n=== Training Set Performance ===")
    print(f"Accuracy:           {train_metrics['accuracy']:.4f}")
    print(f"Precision (macro):  {train_metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {train_metrics['recall_macro']:.4f}")
    print(f"F1-score (macro):   {train_metrics['f1_macro']:.4f}")

    print("\n=== Testing Set Performance ===")
    print(f"Accuracy:           {test_metrics['accuracy']:.4f}")
    print(f"Precision (macro):  {test_metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {test_metrics['recall_macro']:.4f}")
    print(f"F1-score (macro):   {test_metrics['f1_macro']:.4f}")
    print(f"Precision (wt):     {test_metrics['precision_weighted']:.4f}")
    print(f"Recall (wt):        {test_metrics['recall_weighted']:.4f}")
    print(f"F1-score (wt):      {test_metrics['f1_weighted']:.4f}")

    print("\n=== Classification Report (Test Set) ===")
    print(test_metrics["report"])

    print("=== Confusion Matrix (Test Set) ===")
    print("                 Predicted Fake (0)  Predicted Real (1)")
    print(f"Actual Fake (0)  {cm[0, 0]:>18}  {cm[0, 1]:>18}")
    print(f"Actual Real (1)  {cm[1, 0]:>18}  {cm[1, 1]:>18}")

    print(f"\nTrained pipeline saved successfully to: {saved_path}")


def main() -> None:
    """Run data loading, stratified training, evaluation, and model saving."""
    try:
        df = load_dataset()
        pipeline, results = train_and_evaluate(df)
        saved_path = save_pipeline(pipeline, MODEL_PATH)
        print_results(results, saved_path)
    except (FileNotFoundError, ValueError, pd.errors.EmptyDataError, OSError) as exc:
        print(f"Error during model training pipeline: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error during model training: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
