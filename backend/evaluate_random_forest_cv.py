
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_features.npz"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "random_forest_cv_predictions.csv"
)


def main():

    with np.load(INPUT_FILE, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]
        sequence_ids = data["sequence_ids"]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nRunning 5-fold cross-validation...")

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy",
        n_jobs=1
    )

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        n_jobs=1
    )

    labels = np.unique(y)

    print("\n========== CROSS-VALIDATION RESULTS ==========\n")

    for i, score in enumerate(scores, start=1):
        print(f"Fold {i}: {score * 100:.2f}%")

    print("\nMean accuracy:", f"{scores.mean() * 100:.2f}%")
    print("Standard deviation:", f"{scores.std() * 100:.2f}%")

    print("\nClassification report:\n")

    print(classification_report(
        y,
        predictions,
        labels=labels,
        target_names=labels,
        zero_division=0
    ))

    print("Confusion matrix:\n")

    print(pd.DataFrame(
        confusion_matrix(y, predictions, labels=labels),
        index=labels,
        columns=labels
    ))

    results = pd.DataFrame({
        "sequence_id": sequence_ids,
        "actual_label": y,
        "predicted_label": predictions,
        "correct": y == predictions
    })

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nCross-validation predictions saved to:", OUTPUT_FILE)

    print("\n========== EVALUATION COMPLETE ==========\n")


if __name__ == "__main__":
    main()
