
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ML_READY_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_ready_sequences.jsonl"
)

VOCABULARY_FILE = (
    PROJECT_ROOT / "data" / "annotations" / "vocabulary.json"
)

OUTPUT_NPZ = (
    PROJECT_ROOT / "data" / "processed" / "ml_features.npz"
)

OUTPUT_CSV = (
    PROJECT_ROOT / "data" / "processed" / "ml_features.csv"
)


FEATURES_COUNT = 137
HAND_SIDES = ("Left", "Right")


def load_vocabulary():
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    return {
        sign["label"].upper()
        for sign in vocabulary["signs"]
    }


def sequence_to_vector(sequence):
    frames = sequence.get("frames")

    if not isinstance(frames, list) or not frames:
        raise ValueError("Sequence has no valid frames.")

    # Store feature vectors separately for each hand
    hand_features = {
        "Left": [],
        "Right": []
    }

    # Count frames in which each hand appears
    hand_presence = {
        "Left": 0,
        "Right": 0
    }

    for frame_index, frame in enumerate(frames):

        if not isinstance(frame, dict):
            raise ValueError(f"Invalid frame at index {frame_index}.")

        hands = frame.get("hands", [])

        if not isinstance(hands, list):
            raise ValueError(f"Invalid hands list at frame {frame_index}.")

        detected_sides = set()

        for hand_index, hand in enumerate(hands):

            side = hand.get("handedness")

            if side not in HAND_SIDES:
                raise ValueError(
                    f"Unknown handedness at frame {frame_index}."
                )

            features = hand.get("features")

            if (
                not isinstance(features, list)
                or len(features) != FEATURES_COUNT
            ):
                raise ValueError(
                    f"Invalid feature vector at frame {frame_index}."
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in features
            ):
                raise ValueError(
                    f"Non-finite feature value at frame {frame_index}."
                )

            hand_features[side].append(features)
            detected_sides.add(side)

        for side in detected_sides:
            hand_presence[side] += 1

    # Build one fixed-size feature vector
    sequence_vector = []
    feature_names = []

    total_frames = len(frames)

    for side in HAND_SIDES:

        vectors = hand_features[side]

        if vectors:
            values = np.asarray(vectors, dtype=np.float64)

            mean_features = np.mean(values, axis=0)
            std_features = np.std(values, axis=0)

        else:
            mean_features = np.zeros(FEATURES_COUNT)
            std_features = np.zeros(FEATURES_COUNT)

        # Mean features
        sequence_vector.extend(mean_features)

        feature_names.extend([
            f"{side.lower()}_mean_{i}"
            for i in range(FEATURES_COUNT)
        ])

        # Standard deviation features
        sequence_vector.extend(std_features)

        feature_names.extend([
            f"{side.lower()}_std_{i}"
            for i in range(FEATURES_COUNT)
        ])

        # Hand detection ratio
        detection_ratio = hand_presence[side] / total_frames

        sequence_vector.append(detection_ratio)
        feature_names.append(
            f"{side.lower()}_detection_ratio"
        )

    return np.asarray(sequence_vector), feature_names


def main():

    if not ML_READY_FILE.exists():
        raise FileNotFoundError(
            f"ML-ready dataset not found: {ML_READY_FILE}"
        )

    if not VOCABULARY_FILE.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {VOCABULARY_FILE}"
        )

    vocabulary_labels = load_vocabulary()

    sequences = []

    # Load the dataset
    with open(ML_READY_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                sequence = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from error

            sequences.append(sequence)

    if not sequences:
        raise ValueError("The ML-ready dataset is empty.")

    X = []
    y = []

    sequence_ids = []
    signer_ids = []
    feature_names = None

    seen_ids = set()

    # Convert every complete recording into one vector
    for sequence in sequences:

        label = sequence.get("label", "").upper()
        sequence_id = sequence.get("sequence_id")

        if label not in vocabulary_labels:
            raise ValueError(
                f"Unknown vocabulary label: {label}"
            )

        if not sequence_id or sequence_id in seen_ids:
            raise ValueError(
                f"Missing or duplicate sequence ID: {sequence_id}"
            )

        seen_ids.add(sequence_id)

        vector, current_feature_names = sequence_to_vector(sequence)

        if feature_names is None:
            feature_names = current_feature_names

        elif current_feature_names != feature_names:
            raise ValueError("Inconsistent feature structure.")

        X.append(vector)
        y.append(label)

        sequence_ids.append(sequence_id)
        signer_ids.append(sequence.get("signer_id", "UNKNOWN"))

    # Convert to NumPy arrays
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=str)

    print("\n========== ML FEATURE PREPARATION ==========\n")

    print("Total recordings:", len(X))
    print("Features per recording:", X.shape[1])
    print("Feature matrix shape:", X.shape)
    print("Label distribution:")

    counts = Counter(y)

    for label in sorted(vocabulary_labels):
        print(f"  {label}: {counts[label]}")

    if len(counts) != len(vocabulary_labels):
        print("\nWARNING: Some vocabulary labels have no recordings.")

    if X.shape[1] != 550:
        raise ValueError(
            f"Expected 550 features, got {X.shape[1]}."
        )

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains invalid values.")

    # Save the numerical dataset
    np.savez_compressed(
        OUTPUT_NPZ,
        X=X,
        y=y,
        sequence_ids=np.asarray(sequence_ids),
        signer_ids=np.asarray(signer_ids),
        feature_names=np.asarray(feature_names)
    )

    # Also export a readable CSV
    df = pd.DataFrame(X, columns=feature_names)

    df.insert(0, "label", y)
    df.insert(0, "sequence_id", sequence_ids)
    df.insert(2, "signer_id", signer_ids)

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nSaved numerical dataset:", OUTPUT_NPZ)
    print("Saved CSV dataset:", OUTPUT_CSV)

    print("\n========== PREPARATION COMPLETE ==========\n")


if __name__ == "__main__":
    main()
