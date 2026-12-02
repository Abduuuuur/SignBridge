
import numpy as np
from pathlib import Path
from collections import Counter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEMPORAL_FILE = (
    PROJECT_ROOT / "data" / "processed" / "temporal_dataset.npz"
)

RF_SPLIT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_train_test_split.npz"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "temporal_train_test_split.npz"
)


def main():

    if not TEMPORAL_FILE.exists():
        raise FileNotFoundError(f"Not found: {TEMPORAL_FILE}")

    if not RF_SPLIT_FILE.exists():
        raise FileNotFoundError(f"Not found: {RF_SPLIT_FILE}")

    # Load temporal dataset
    with np.load(TEMPORAL_FILE, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"]
        lengths = data["lengths"]
        sequence_ids = data["sequence_ids"]
        signer_ids = data["signer_ids"]
        feature_names = data["feature_names"]

    # Load the exact Random Forest split
    with np.load(RF_SPLIT_FILE, allow_pickle=False) as data:
        ids_train = data["ids_train"]
        ids_test = data["ids_test"]
        expected_y_train = data["y_train"]
        expected_y_test = data["y_test"]

    if len(set(sequence_ids.tolist())) != len(sequence_ids):
        raise ValueError("Duplicate temporal sequence IDs detected.")

    # Map each recording ID to its position in the temporal dataset
    id_to_index = {
        sequence_id: index
        for index, sequence_id in enumerate(sequence_ids)
    }

    if len(ids_train) + len(ids_test) != len(sequence_ids):
        raise ValueError("Split does not contain all recordings.")

    all_split_ids = list(ids_train) + list(ids_test)

    if len(set(all_split_ids)) != len(all_split_ids):
        raise ValueError("Duplicate IDs found in the split.")

    if set(all_split_ids) != set(sequence_ids.tolist()):
        raise ValueError("Temporal IDs do not match Random Forest IDs.")

    # Retrieve the same recordings used by Random Forest
    train_indices = np.array([
        id_to_index[sequence_id]
        for sequence_id in ids_train
    ])

    test_indices = np.array([
        id_to_index[sequence_id]
        for sequence_id in ids_test
    ])

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    lengths_train = lengths[train_indices]
    lengths_test = lengths[test_indices]

    signer_ids_train = signer_ids[train_indices]
    signer_ids_test = signer_ids[test_indices]

    # Verify labels match the Random Forest split
    if not np.array_equal(y_train, expected_y_train):
        raise ValueError("Training labels do not match RF split.")

    if not np.array_equal(y_test, expected_y_test):
        raise ValueError("Testing labels do not match RF split.")

    # Check no recording leakage
    if set(ids_train) & set(ids_test):
        raise ValueError("Recording overlap detected.")

    # Save the temporal split
    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        lengths_train=lengths_train,
        lengths_test=lengths_test,
        ids_train=ids_train,
        ids_test=ids_test,
        signer_ids_train=signer_ids_train,
        signer_ids_test=signer_ids_test,
        feature_names=feature_names
    )

    print("\n========== TEMPORAL DATASET SPLIT ==========\n")

    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining lengths:", lengths_train.shape)
    print("Testing lengths:", lengths_test.shape)

    print("\nTraining label distribution:")
    for label, count in sorted(Counter(y_train).items()):
        print(f"  {label}: {count}")

    print("\nTesting label distribution:")
    for label, count in sorted(Counter(y_test).items()):
        print(f"  {label}: {count}")

    print("\nRecording overlap:", len(set(ids_train) & set(ids_test)))

    print("\nSaved to:", OUTPUT_FILE)

    print("\n========== SPLIT COMPLETE ==========\n")


if __name__ == "__main__":
    main()
