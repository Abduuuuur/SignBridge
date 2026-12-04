
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = ROOT / "data" / "processed" / "continuous_sequences.jsonl"
VOCABULARY_FILE = ROOT / "data" / "annotations" / "vocabulary.json"

with open(VOCABULARY_FILE, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

valid_labels = {
    sign["label"] for sign in vocabulary["signs"]
}

sequences = []

with open(DATASET_FILE, "r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            sequences.append(json.loads(line))

label_counts = Counter()
total_frames = 0
total_annotations = 0
total_covered_frames = 0
issues = []

print("\n========== CONTINUOUS DATASET AUDIT ==========\n")

for sequence in sequences:
    sequence_id = sequence["sequence_id"]
    frames = sequence.get("frames", [])
    annotations = sequence.get("annotations", [])

    frame_count = len(frames)
    total_frames += frame_count
    total_annotations += len(annotations)

    intervals = []
    covered = set()

    for annotation in annotations:
        label = annotation.get("label")
        start = annotation.get("start_frame")
        end = annotation.get("end_frame")

        label_counts[label] += 1

        if label not in valid_labels:
            issues.append(f"{sequence_id}: Unknown label {label}")

        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 0
            or end < start
            or end >= frame_count
        ):
            issues.append(
                f"{sequence_id}: Invalid boundaries for {label}"
            )
            continue

        intervals.append((start, end, label))
        covered.update(range(start, end + 1))

    intervals.sort()

    for previous, current in zip(intervals, intervals[1:]):
        if current[0] <= previous[1]:
            issues.append(
                f"{sequence_id}: Overlap between "
                f"{previous[2]} and {current[2]}"
            )

    total_covered_frames += len(covered)

    print(f"Recording: {sequence_id}")
    print(f"Frames: {frame_count}")
    print(f"Annotations: {len(annotations)}")
    print(f"Annotated coverage: {len(covered) / frame_count * 100:.1f}%"
          if frame_count else "Annotated coverage: 0%")
    print("-" * 45)

print("\n========== SUMMARY ==========\n")

print(f"Total recordings: {len(sequences)}")
print(f"Total frames: {total_frames}")
print(f"Total annotations: {total_annotations}")

print("\nAnnotations per sign:")

for label in sorted(valid_labels):
    print(f"{label}: {label_counts[label]}")

coverage = (
    total_covered_frames / total_frames * 100
    if total_frames else 0
)

print(f"\nOverall annotated coverage: {coverage:.1f}%")

print(f"\nData issues: {len(issues)}")

for issue in issues:
    print("WARNING:", issue)

if not issues:
    print("No structural annotation issues found.")
