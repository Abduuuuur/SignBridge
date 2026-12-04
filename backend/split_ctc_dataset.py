
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "ctc_dataset.npz"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ctc_train_val_test_split.npz"

RANDOM_SEED = 42


def split_targets(targets, target_lengths, indices):
    """Extract and concatenate targets for selected recordings."""
    all_targets = []
    selected_lengths = []

    offsets = np.concatenate([
        [0],
        np.cumsum(target_lengths)
    ])

    for index in indices:
        start = int(offsets[index])
        end = int(offsets[index + 1])

        all_targets.append(targets[start:end])
        selected_lengths.append(target_lengths[index])

    if all_targets:
        flattened = np.concatenate(all_targets)
    else:
        flattened = np.array([], dtype=targets.dtype)

    return flattened, np.array(selected_lengths, dtype=np.int64)


def main():
    data = np.load(DATASET_PATH, allow_pickle=False)

    X = data["X"]
    input_lengths = data["input_lengths"]
    targets = data["targets"]
    target_lengths = data["target_lengths"]
    sequence_ids = data["sequence_ids"]
    signer_ids = data["signer_ids"]

    total_recordings = len(X)

    if total_recordings < 3:
        raise ValueError("At least 3 recordings are required.")

    if total_recordings != 7:
        raise ValueError(
            f"Expected 7 recordings for this pilot split, found {total_recordings}."
        )

    # Deterministic recording-level split: 5 train, 1 validation, 1 test.
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_indices = rng.permutation(total_recordings)

    train_indices = shuffled_indices[:5]
    val_indices = shuffled_indices[5:6]
    test_indices = shuffled_indices[6:7]

    splits = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }

    output = {}

    for split_name, indices in splits.items():
        split_targets_array, split_target_lengths = split_targets(
            targets,
            target_lengths,
            indices
        )

        output[f"X_{split_name}"] = X[indices]
        output[f"input_lengths_{split_name}"] = input_lengths[indices]
        output[f"targets_{split_name}"] = split_targets_array
        output[f"target_lengths_{split_name}"] = split_target_lengths
        output[f"sequence_ids_{split_name}"] = sequence_ids[indices]
        output[f"signer_ids_{split_name}"] = signer_ids[indices]

    # Preserve shared model metadata.
    output["classes"] = data["classes"]
    output["blank_index"] = data["blank_index"]
    output["feature_names"] = data["feature_names"]

    np.savez_compressed(OUTPUT_PATH, **output)

    print("\n========== CTC DATASET SPLIT ==========")

    for split_name, indices in splits.items():
        print(f"\n{split_name.upper()} ({len(indices)} recordings)")

        for index in indices:
            print(f"  {sequence_ids[index]}")

    print("\n========== SPLIT SUMMARY ==========")
    print(f"Training recordings:   {len(train_indices)}")
    print(f"Validation recordings: {len(val_indices)}")
    print(f"Test recordings:       {len(test_indices)}")
    print(f"\nSaved: {OUTPUT_PATH}")
    print("======================================")


if __name__ == "__main__":
    main()

