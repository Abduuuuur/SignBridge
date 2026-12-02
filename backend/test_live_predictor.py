
import json
from pathlib import Path

import numpy as np

from app.models.predictor import SignPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml_ready_sequences.jsonl"
)


def main():

    predictor = SignPredictor()

    # Load one real recording
    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        recording = json.loads(file.readline())

    frames = recording["frames"]

    sequence = []

    for frame in frames:

        hands = sorted(
            frame["hands"],
            key=lambda hand: hand["landmarks"][0]["x"]
        )

        hand_1 = np.zeros(137, dtype=np.float32)
        hand_2 = np.zeros(137, dtype=np.float32)

        present_1 = 0.0
        present_2 = 0.0

        if len(hands) >= 1:
            hand_1 = np.asarray(
                hands[0]["features"],
                dtype=np.float32
            )
            present_1 = 1.0

        if len(hands) >= 2:
            hand_2 = np.asarray(
                hands[1]["features"],
                dtype=np.float32
            )
            present_2 = 1.0

        frame_features = np.concatenate([
            hand_1,
            hand_2,
            [present_1, present_2]
        ])

        sequence.append(frame_features)

    sequence = np.asarray(sequence, dtype=np.float32)

    result = predictor.predict(sequence)

    print("\n========== PREDICTION TEST ==========")

    print("Actual label:", recording["label"])
    print("Predicted label:", result["label"])
    print("Confidence:", result["confidence"], "%")

    print("\nAll probabilities:")

    for label, probability in result["probabilities"].items():
        print(f"{label}: {probability:.2f}%")

    print("\n=====================================")


if __name__ == "__main__":
    main()
