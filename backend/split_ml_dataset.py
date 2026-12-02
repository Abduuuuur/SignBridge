
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_features.npz"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_train_test_split.npz"
)


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_FILE}"
        )

    # Load prepared features
    with np.load(INPUT_FILE, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]
        sequence_ids = data["sequence_ids"]
        feature_names = data["feature_names"]

    # Basic checks
    if X.ndim != 2:
        raise ValueError("Feature matrix must be two-dimensional.")

    if len(X) != len(y):
        raise ValueError("Features and labels have different lengths.")

    if len(sequence_ids) != len(y):
        raise ValueError("Sequence IDs and labels have different lengths.")

    if X.shape[1] != 550:
        raise ValueError(f"Expected 550 features, got {X.shape[1]}.")

    if len(set(sequence_ids.tolist())) != len(sequence_ids):
        raise ValueError("Duplicate sequence IDs detected.")

    # Stratified split by complete recording
    indices = np.arange(len(y))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    ids_train = sequence_ids[train_indices]
    ids_test = sequence_ids[test_indices]

    # Check that no recording appears in both sets
    if set(ids_train) & set(ids_test):
        raise ValueError("Data leakage: recording found in both sets.")

    # Save the split
    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test,
        feature_names=feature_names
    )

    print("\n========== DATASET SPLIT ==========\n")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nTraining distribution:")

    for label, count in sorted(Counter(y_train).items()):
        print(f"  {label}: {count}")

    print("\nTesting distribution:")

    for label, count in sorted(Counter(y_test).items()):
        print(f"  {label}: {count}")

    print("\nTraining matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)

    print("\nRecording overlap:", len(set(ids_train) & set(ids_test)))

    print("\nSaved split to:", OUTPUT_FILE)

    print("\n========== SPLIT COMPLETE ==========\n")


if __name__ == "__main__":
    main()
