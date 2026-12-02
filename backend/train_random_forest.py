
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_train_test_split.npz"
)

MODEL_DIR = PROJECT_ROOT / "saved_models"

MODEL_FILE = MODEL_DIR / "random_forest_baseline.joblib"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Training split not found: {INPUT_FILE}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load training and testing data
    with np.load(INPUT_FILE, allow_pickle=False) as data:
        X_train = data["X_train"]
        X_test = data["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        ids_train = data["ids_train"]
        ids_test = data["ids_test"]
        feature_names = data["feature_names"]

    # Verify the dataset
    if X_train.shape[1] != 550 or X_test.shape[1] != 550:
        raise ValueError("Expected 550 features per recording.")

    if set(ids_train) & set(ids_test):
        raise ValueError("Training/testing recording overlap detected.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Invalid numerical values detected.")

    classes = np.unique(np.concatenate([y_train, y_test]))

    if len(classes) != 5:
        raise ValueError(
            f"Expected 5 classes, found {len(classes)}."
        )

    # Create the Random Forest model
    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    # Train
    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    # Predict on unseen test recordings
    predictions = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== RANDOM FOREST RESULTS ==========\n")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Features per recording:", X_train.shape[1])

    print("\nAccuracy:", f"{accuracy * 100:.2f}%")

    print("\nClassification report:\n")

    report = classification_report(
        y_test,
        predictions,
        labels=classes,
        target_names=classes,
        zero_division=0
    )

    print(report)

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    )

    matrix_df.index.name = "Actual"
    matrix_df.columns.name = "Predicted"

    print("Confusion matrix:\n")
    print(matrix_df)

    matrix_path = PROCESSED_DIR / "random_forest_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    # Save individual predictions for inspection
    predictions_df = pd.DataFrame({
        "sequence_id": ids_test,
        "actual_label": y_test,
        "predicted_label": predictions,
        "correct": y_test == predictions
    })

    predictions_path = (
        PROCESSED_DIR / "random_forest_predictions.csv"
    )

    predictions_df.to_csv(predictions_path, index=False)

    # Feature importance
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values(
        by="importance",
        ascending=False
    )

    importance_path = (
        PROCESSED_DIR / "random_forest_feature_importance.csv"
    )

    importance_df.to_csv(importance_path, index=False)

    print("\nTop 15 important features:\n")
    print(importance_df.head(15).to_string(index=False))

    # Save model and feature metadata
    artifact = {
        "model": model,
        "feature_names": feature_names.tolist(),
        "classes": model.classes_.tolist(),
        "n_features": X_train.shape[1]
    }

    joblib.dump(artifact, MODEL_FILE)

    print("\nModel saved to:", MODEL_FILE)
    print("Confusion matrix saved to:", matrix_path)
    print("Predictions saved to:", predictions_path)
    print("Feature importance saved to:", importance_path)

    print("\n========== TRAINING COMPLETE ==========\n")


if __name__ == "__main__":
    main()
