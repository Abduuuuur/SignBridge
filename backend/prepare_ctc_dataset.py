
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "continuous_sequences.jsonl"
)

VOCABULARY_FILE = (
    PROJECT_ROOT / "data" / "annotations"
    / "vocabulary.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "ctc_dataset.npz"
)

FEATURES_COUNT = 137
FRAME_FEATURES_COUNT = 276


def load_vocabulary():
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    classes = [
        sign["label"].upper()
        for sign in vocabulary["signs"]
    ]

    if len(classes) != len(set(classes)):
        raise ValueError("Duplicate vocabulary labels.")

    return classes


def extract_frame_features(frame, sequence_id, frame_index):

    hands = frame.get("hands", [])

    if not isinstance(hands, list) or len(hands) > 2:
        raise ValueError(
            f"Invalid hands in {sequence_id}, frame {frame_index}."
        )

    hand_vectors = [
        np.zeros(FEATURES_COUNT, dtype=np.float32),
        np.zeros(FEATURES_COUNT, dtype=np.float32)
    ]

    presence = [0.0, 0.0]
    prepared_hands = []

    for hand in hands:

        features = hand.get("features")
        landmarks = hand.get("landmarks")

        if not isinstance(features, list) or len(features) != FEATURES_COUNT:
            raise ValueError(
                f"Invalid features in {sequence_id}, frame {frame_index}."
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in features
        ):
            raise ValueError(
                f"Non-finite features in {sequence_id}, frame {frame_index}."
            )

        if (
            not isinstance(landmarks, list)
            or len(landmarks) != 21
            or not isinstance(landmarks[0], dict)
        ):
            raise ValueError(
                f"Invalid landmarks in {sequence_id}, frame {frame_index}."
            )

        wrist_x = landmarks[0].get("x")

        if (
            not isinstance(wrist_x, (int, float))
            or isinstance(wrist_x, bool)
            or not math.isfinite(wrist_x)
        ):
            raise ValueError(
                f"Invalid wrist X in {sequence_id}, frame {frame_index}."
            )

        prepared_hands.append({
            "wrist_x": wrist_x,
            "features": np.asarray(features, dtype=np.float32)
        })

    prepared_hands.sort(key=lambda hand: hand["wrist_x"])

    for index, hand in enumerate(prepared_hands):
        hand_vectors[index] = hand["features"]
        presence[index] = 1.0

    return np.concatenate([
        hand_vectors[0],
        hand_vectors[1],
        np.asarray(presence, dtype=np.float32)
    ])


def validate_annotations(sequence, classes):

    sequence_id = sequence["sequence_id"]
    annotations = sequence.get("annotations", [])

    if not isinstance(annotations, list) or not annotations:
        raise ValueError(
            f"No annotations in recording {sequence_id}."
        )

    frame_count = len(sequence["frames"])
    prepared = []

    for annotation in annotations:

        label = annotation.get("label", "").upper()
        start = annotation.get("start_frame")
        end = annotation.get("end_frame")

        if label not in classes:
            raise ValueError(
                f"Unknown label {label} in {sequence_id}."
            )

        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end < start
            or end >= frame_count
        ):
            raise ValueError(
                f"Invalid annotation boundaries in {sequence_id}."
            )

        prepared.append({
            "label": label,
            "start_frame": start,
            "end_frame": end
        })

    prepared.sort(key=lambda item: item["start_frame"])

    for previous, current in zip(prepared, prepared[1:]):
        if current["start_frame"] <= previous["end_frame"]:
            raise ValueError(
                f"Overlapping annotations in {sequence_id}."
            )

    return prepared


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    if not VOCABULARY_FILE.exists():
        raise FileNotFoundError(VOCABULARY_FILE)

    classes = load_vocabulary()

    # CTC blank is a separate class after all sign classes.
    blank_index = len(classes)

    class_to_index = {
        label: index
        for index, label in enumerate(classes)
    }

    sequences = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                sequences.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from error

    if not sequences:
        raise ValueError("No continuous recordings found.")

    sequence_ids = []
    signer_ids = []
    frame_sequences = []
    timestamp_sequences = []
    target_sequences = []
    target_labels = []

    seen_ids = set()

    for sequence in sequences:

        sequence_id = sequence.get("sequence_id")
        signer_id = sequence.get("signer_id", "UNKNOWN")
        frames = sequence.get("frames")

        if not sequence_id or sequence_id in seen_ids:
            raise ValueError(
                f"Missing or duplicate sequence ID: {sequence_id}"
            )

        seen_ids.add(sequence_id)

        if not isinstance(frames, list) or not frames:
            raise ValueError(
                f"No frames in recording {sequence_id}."
            )

        if sequence.get("frame_count") != len(frames):
            raise ValueError(
                f"Frame count mismatch in {sequence_id}."
            )

        annotations = validate_annotations(sequence, classes)

        current_frames = []
        current_timestamps = []
        previous_timestamp = -1
        detected_hand_frames = 0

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

            vector = extract_frame_features(
                frame,
                sequence_id,
                frame_index
            )

            if vector[274] == 1 or vector[275] == 1:
                detected_hand_frames += 1

            current_frames.append(vector)
            current_timestamps.append(timestamp)

        if detected_hand_frames == 0:
            raise ValueError(
                f"No detected hands in {sequence_id}."
            )

        labels = [item["label"] for item in annotations]

        targets = [
            class_to_index[label]
            for label in labels
        ]

        if len(current_frames) < len(targets):
            raise ValueError(
                f"Not enough frames for CTC targets in {sequence_id}."
            )

        frame_sequences.append(current_frames)
        timestamp_sequences.append(current_timestamps)
        target_sequences.append(targets)
        target_labels.append(labels)

        sequence_ids.append(sequence_id)
        signer_ids.append(signer_id)

    # Pad input frames. Original lengths tell CTC which frames are valid.
    input_lengths = np.asarray(
        [len(sequence) for sequence in frame_sequences],
        dtype=np.int64
    )

    max_frames = int(input_lengths.max())

    X = np.zeros(
        (len(frame_sequences), max_frames, FRAME_FEATURES_COUNT),
        dtype=np.float32
    )

    timestamps_ms = np.zeros(
        (len(frame_sequences), max_frames),
        dtype=np.float32
    )

    for index, frames in enumerate(frame_sequences):

        X[index, :len(frames)] = np.asarray(
            frames,
            dtype=np.float32
        )

        timestamps_ms[index, :len(frames)] = (
            np.asarray(timestamp_sequences[index], dtype=np.float32)
            - timestamp_sequences[index][0]
        )

    # CTC targets are concatenated into one flat array.
    target_lengths = np.asarray(
        [len(targets) for targets in target_sequences],
        dtype=np.int64
    )

    targets = np.asarray(
        [label for sequence in target_sequences for label in sequence],
        dtype=np.int64
    )

    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in feature dataset.")

    if len(X) != len(input_lengths):
        raise ValueError("Input length mismatch.")

    if len(targets) != int(target_lengths.sum()):
        raise ValueError("Target length mismatch.")

    feature_names = (
        [f"left_feature_{i}" for i in range(FEATURES_COUNT)]
        + [f"right_feature_{i}" for i in range(FEATURES_COUNT)]
        + ["hand_1_present", "hand_2_present"]
    )

    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        timestamps_ms=timestamps_ms,
        sequence_ids=np.asarray(sequence_ids),
        signer_ids=np.asarray(signer_ids),
        classes=np.asarray(classes),
        blank_index=np.asarray(blank_index),
        feature_names=np.asarray(feature_names)
    )

    # Report
    print("\n========== CTC DATASET PREPARATION ==========\n")

    print("Recordings:", len(X))
    print("Frame features:", X.shape[2])
    print("Dataset shape:", X.shape)

    print("\nVocabulary mapping:")

    for label, index in class_to_index.items():
        print(f"  {label}: {index}")

    print(f"  CTC_BLANK: {blank_index}")

    print("\nInput frame lengths:")
    print("  Minimum:", int(input_lengths.min()))
    print("  Maximum:", int(input_lengths.max()))
    print("  Average:", round(float(input_lengths.mean()), 2))

    print("\nTarget sign distribution:")

    counts = Counter(
        label
        for sequence in target_labels
        for label in sequence
    )

    for label in classes:
        print(f"  {label}: {counts[label]}")

    print("\nTarget sequences:")

    for sequence_id, labels in zip(sequence_ids, target_labels):
        print(f"  {sequence_id}: {' -> '.join(labels)}")

    print("\nTotal target labels:", len(targets))
    print("Blank index:", blank_index)
    print("Saved:", OUTPUT_FILE)

    print("\n========== PREPARATION COMPLETE ==========\n")


if __name__ == "__main__":
    main()
