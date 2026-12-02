
import json
import math
from pathlib import Path

import pandas as pd


# Dataset location
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_FILE = PROJECT_ROOT / "data" / "processed" / "sequences.jsonl"

VOCABULARY_FILE = (
    PROJECT_ROOT / "data" / "annotations" / "vocabulary.json"
)

ML_DATASET_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_ready_sequences.jsonl"
)

REVIEW_DATASET_FILE = (
    PROJECT_ROOT / "data" / "processed" / "ml_review_sequences.jsonl"
)

FEATURES_COUNT = 137
LANDMARKS_COUNT = 21
MIN_DURATION = 3.0
MAX_DURATION = 6.0
MIN_DETECTION_RATE = 60.0


def analyze_sequence(sequence):
    frames = sequence.get("frames", [])

    total_frames = len(frames)

    detected_frames = sum(
        1 for frame in frames
        if len(frame.get("hands", [])) > 0
    )

    empty_frames = total_frames - detected_frames

    total_hand_detections = sum(
        len(frame.get("hands", []))
        for frame in frames
    )

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames > 0 else 0
    )

    timestamps = [
        frame.get("timestamp")
        for frame in frames
    ]

    duration = (
        (timestamps[-1] - timestamps[0]) / 1000
        if len(timestamps) >= 2 else 0
    )

    # Validate feature vectors and landmarks
    invalid_features = 0
    invalid_landmarks = 0

    for frame in frames:
        for hand in frame.get("hands", []):
            features = hand.get("features", [])
            landmarks = hand.get("landmarks", [])

            if (
                not isinstance(features, list)
                or len(features) != FEATURES_COUNT
                or not all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(v)
                    for v in features
                )
            ):
                invalid_features += 1

            valid_landmarks = (
                isinstance(landmarks, list)
                and len(landmarks) == LANDMARKS_COUNT
            )

            if valid_landmarks:
                for point in landmarks:
                    if not isinstance(point, dict):
                        valid_landmarks = False
                        break

                    for coordinate in ("x", "y", "z"):
                        value = point.get(coordinate)

                        if (
                            not isinstance(value, (int, float))
                            or isinstance(value, bool)
                            or not math.isfinite(value)
                        ):
                            valid_landmarks = False
                            break

                    if not valid_landmarks:
                        break

            if not valid_landmarks:
                invalid_landmarks += 1

    
    # Structural validity
    is_valid = (
        total_frames >= 10
        and detected_frames > 0
        and invalid_features == 0
        and invalid_landmarks == 0
    )

    # Recording quality warnings
    quality_warnings = []

    if duration < MIN_DURATION:
        quality_warnings.append("Recording too short")

    elif duration > MAX_DURATION:
        quality_warnings.append("Recording too long")

    if detection_rate < MIN_DETECTION_RATE:
        quality_warnings.append("Low hand detection rate")

    quality_status = (
        "needs_review"
        if quality_warnings or not is_valid
        else "good"
    )

    return {
        "sequence_id": sequence.get("sequence_id", "unknown"),
        "label": sequence.get("label", "UNKNOWN"),
        "signer_id": sequence.get("signer_id", "UNKNOWN"),
        "total_frames": total_frames,
        "duration_seconds": round(duration, 2),
        "detected_frames": detected_frames,
        "empty_frames": empty_frames,
        "hand_detections": total_hand_detections,
        "detection_rate": round(detection_rate, 2),
        "invalid_features": invalid_features,
        "invalid_landmarks": invalid_landmarks,
        "valid": is_valid,
        "quality_status": quality_status,
        "quality_warnings": quality_warnings
    }



def main():
    if not DATASET_FILE.exists():
        print("Dataset file not found:", DATASET_FILE)
        return

    sequences = []

    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                sequences.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Invalid JSON on line {line_number}")

    if not sequences:
        print("No sequences found.")
        return

    results = [
        analyze_sequence(sequence)
        for sequence in sequences
    ]

    # Load the official vocabulary labels
    with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    vocabulary_labels = {
        sign["label"].upper()
        for sign in vocabulary["signs"]
    }

    ml_ready_sequences = []
    review_sequences = []

    for sequence, analysis in zip(sequences, results):

        label = sequence.get("label", "").upper()

        # Ignore technical test labels
        if label not in vocabulary_labels:
            continue

        # Ignore structurally invalid recordings
        if not analysis["valid"]:
            continue

        if analysis["quality_status"] == "good":
            ml_ready_sequences.append(sequence)

        elif analysis["quality_status"] == "needs_review":
            review_sequences.append(sequence)

    # Export ML-ready sequences
    with open(ML_DATASET_FILE, "w", encoding="utf-8") as file:
        for sequence in ml_ready_sequences:
            file.write(json.dumps(sequence) + "\n")

    # Export recordings requiring manual review
    with open(REVIEW_DATASET_FILE, "w", encoding="utf-8") as file:
        for sequence in review_sequences:
            file.write(json.dumps(sequence) + "\n")

    print("\n========== ML DATASET PREPARATION ==========\n")
    print("ML-ready recordings:", len(ml_ready_sequences))
    print("Recordings needing review:", len(review_sequences))
    print("Technical labels excluded:",
          len(sequences) - len(ml_ready_sequences) - len(review_sequences)
          - sum(
              1 for sequence, analysis in zip(sequences, results)
              if sequence.get("label", "").upper() in vocabulary_labels
              and not analysis["valid"]
          ))

    print("\nML dataset saved to:", ML_DATASET_FILE)
    print("Review dataset saved to:", REVIEW_DATASET_FILE)


    df = pd.DataFrame(results)
    valid_df = df[df["valid"] == True].copy()

    # Export the complete analysis
    report_path = PROJECT_ROOT / "data" / "processed" / "dataset_report.csv"
    df.to_csv(report_path, index=False)

    print("CSV report saved to:", report_path)

    print("\n========== SIGNBRIDGE DATASET REPORT ==========\n")

    print("Total sequences:", len(df))
    print("Valid sequences:", int(df["valid"].sum()))
    print("Invalid sequences:", int((~df["valid"]).sum()))

    print("\n========== LABEL DISTRIBUTION ==========\n")
    print(df["label"].value_counts().to_string())

    print("\n========== VALID DATASET STATISTICS ==========\n")

    if not valid_df.empty:
        print("Valid sequences:", len(valid_df))

        print("Average frames:",
            round(valid_df["total_frames"].mean(), 2))

        print("Average duration:",
            round(valid_df["duration_seconds"].mean(), 2), "seconds")

        print("Average detection rate:",
            round(valid_df["detection_rate"].mean(), 2), "%")

        print("\nValid label distribution:")
        print(valid_df["label"].value_counts().to_string())
    else:
        print("No valid sequences available.")

    print("\n========== SEQUENCE DETAILS ==========\n")

    columns = [
        "sequence_id",
        "label",
        "total_frames",
        "duration_seconds",
        "detection_rate",
        "invalid_features",
        "invalid_landmarks",
        "valid"
    ]

    print(df[columns].to_string(index=False))

    print("\n========== END OF REPORT ==========\n")


if __name__ == "__main__":
    main()
