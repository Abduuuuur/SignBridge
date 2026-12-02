
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_ready_sequences.jsonl"
)

VOCABULARY_FILE = (
    PROJECT_ROOT / "data" / "annotations" / "vocabulary.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "temporal_dataset.npz"
)


FEATURES_COUNT = 137
FRAME_FEATURES_COUNT = 276

HAND_SIDES = ("Left", "Right")


def load_vocabulary():
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    return {
        sign["label"].upper()
        for sign in vocabulary["signs"]
    }



def extract_frame_features(frame, frame_index):
    """
    Convert one frame into:
    137 features for hand slot 1
    137 features for hand slot 2
    2 presence indicators

    When two hands are detected, sort them by wrist x-coordinate.
    """

    hands = frame.get("hands", [])

    if not isinstance(hands, list):
        raise ValueError(
            f"Invalid hands list at frame {frame_index}."
        )

    if len(hands) > 2:
        raise ValueError(
            f"More than two hands at frame {frame_index}."
        )

    hand_vectors = [
        np.zeros(FEATURES_COUNT, dtype=np.float32),
        np.zeros(FEATURES_COUNT, dtype=np.float32)
    ]

    presence = [0.0, 0.0]

    prepared_hands = []

    for hand in hands:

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
                f"Invalid numerical feature at frame {frame_index}."
            )

        landmarks = hand.get("landmarks")

        if (
            not isinstance(landmarks, list)
            or len(landmarks) != 21
            or not isinstance(landmarks[0], dict)
        ):
            raise ValueError(
                f"Invalid landmarks at frame {frame_index}."
            )

        wrist_x = landmarks[0].get("x")

        if (
            not isinstance(wrist_x, (int, float))
            or isinstance(wrist_x, bool)
            or not math.isfinite(wrist_x)
        ):
            raise ValueError(
                f"Invalid wrist position at frame {frame_index}."
            )

        prepared_hands.append({
            "wrist_x": wrist_x,
            "features": np.asarray(
                features,
                dtype=np.float32
            )
        })

    # Sort detected hands from left to right in camera coordinates
    prepared_hands.sort(key=lambda hand: hand["wrist_x"])

    # Assign the sorted hands to the two slots
    for index, hand in enumerate(prepared_hands):

        hand_vectors[index] = hand["features"]
        presence[index] = 1.0

    frame_vector = np.concatenate([
        hand_vectors[0],
        hand_vectors[1],
        np.asarray(presence, dtype=np.float32)
    ])

    return frame_vector



def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"ML-ready dataset not found: {INPUT_FILE}"
        )

    if not VOCABULARY_FILE.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found: {VOCABULARY_FILE}"
        )

    vocabulary_labels = load_vocabulary()

    sequences = []

    # Load complete recordings
    with open(INPUT_FILE, "r", encoding="utf-8") as file:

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
        raise ValueError("No recordings found.")

    # Validate labels and sequence IDs
    sequence_ids = []
    labels = []
    signer_ids = []
    frame_sequences = []
    timestamp_sequences = []

    seen_ids = set()

    for sequence in sequences:

        label = sequence.get("label", "").upper()
        sequence_id = sequence.get("sequence_id")
        signer_id = sequence.get("signer_id", "UNKNOWN")

        if label not in vocabulary_labels:
            raise ValueError(f"Unknown label: {label}")

        if not sequence_id or sequence_id in seen_ids:
            raise ValueError(
                f"Missing or duplicate sequence ID: {sequence_id}"
            )

        seen_ids.add(sequence_id)

        frames = sequence.get("frames")

        if not isinstance(frames, list) or not frames:
            raise ValueError(
                f"Sequence {sequence_id} has no frames."
            )

        current_frames = []
        current_timestamps = []
        detected_hand_frames = 0

        previous_timestamp = -1

        # Convert every frame
        for frame_index, frame in enumerate(frames):

            timestamp = frame.get("timestamp")

            if (
                not isinstance(timestamp, (int, float))
                or isinstance(timestamp, bool)
                or not math.isfinite(timestamp)
                or timestamp < previous_timestamp
            ):
                raise ValueError(
                    f"Invalid timestamp in {sequence_id}, "
                    f"frame {frame_index}."
                )

            previous_timestamp = timestamp

            frame_vector = extract_frame_features(
                frame,
                frame_index
            )

            if frame_vector[274] == 1 or frame_vector[275] == 1:
                detected_hand_frames += 1

            current_frames.append(frame_vector)
            current_timestamps.append(timestamp)

        if detected_hand_frames == 0:
            raise ValueError(
                f"No detected hands in sequence {sequence_id}."
            )

        frame_sequences.append(current_frames)
        timestamp_sequences.append(current_timestamps)

        sequence_ids.append(sequence_id)
        labels.append(label)
        signer_ids.append(signer_id)

    # Pad sequences to the longest recording
    lengths = np.array(
        [len(sequence) for sequence in frame_sequences],
        dtype=np.int64
    )

    max_frames = int(lengths.max())

    X = np.zeros(
        (len(sequences), max_frames, FRAME_FEATURES_COUNT),
        dtype=np.float32
    )

    timestamps_ms = np.zeros(
        (len(sequences), max_frames),
        dtype=np.float32
    )

    for index, sequence in enumerate(frame_sequences):

        sequence_length = len(sequence)

        X[index, :sequence_length, :] = np.asarray(
            sequence,
            dtype=np.float32
        )

        # Store timestamps relative to the beginning
        relative_timestamps = (
            np.asarray(timestamp_sequences[index], dtype=np.float32)
            - timestamp_sequences[index][0]
        )

        timestamps_ms[index, :sequence_length] = relative_timestamps

    y = np.asarray(labels, dtype=str)

    feature_names = (
        [f"left_feature_{i}" for i in range(FEATURES_COUNT)]
        + [f"right_feature_{i}" for i in range(FEATURES_COUNT)]
        + ["hand_1_present", "hand_2_present"]
    )

    # Final checks
    if X.shape[2] != FRAME_FEATURES_COUNT:
        raise ValueError("Incorrect frame feature dimension.")

    if len(X) != len(y):
        raise ValueError("Number of sequences and labels differs.")

    if not np.isfinite(X).all():
        raise ValueError("Invalid values in temporal dataset.")

    # Save the temporal dataset
    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        y=y,
        lengths=lengths,
        timestamps_ms=timestamps_ms,
        sequence_ids=np.asarray(sequence_ids),
        signer_ids=np.asarray(signer_ids),
        feature_names=np.asarray(feature_names)
    )

    # Report
    print("\n========== TEMPORAL DATASET PREPARATION ==========\n")

    print("Total recordings:", len(X))
    print("Features per frame:", X.shape[2])
    print("Maximum frames:", max_frames)
    print("Minimum frames:", int(lengths.min()))
    print("Average frames:", round(float(lengths.mean()), 2))

    print("\nTemporal dataset shape:", X.shape)

    print("\nLabel distribution:")

    counts = Counter(y)

    for label in sorted(vocabulary_labels):
        print(f"  {label}: {counts[label]}")

    print("\nFeature breakdown:")
    print("  Left hand: 137")
    print("  Right hand: 137")
    print("  Presence indicators: 2")

    print("\nSaved temporal dataset:", OUTPUT_FILE)

    print("\n========== PREPARATION COMPLETE ==========\n")


if __name__ == "__main__":
    main()
