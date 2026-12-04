
from pathlib import Path

import numpy as np
import torch

from app.models.ctc_bilstm import CTCBiLSTM


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ctc_dataset.npz"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "saved_models"
    / "ctc_bilstm_baseline.pth"
)

HAND_FEATURES = 137

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Normalization
# --------------------------------------------------

def normalize_sequence(sequence, means, stds):

    sequence = sequence.astype(np.float32).copy()

    for slot in range(2):

        start = slot * HAND_FEATURES
        end = start + HAND_FEATURES
        presence_index = 274 + slot

        present = sequence[:, presence_index] >= 0.5

        normalized = (
            sequence[:, start:end] - means[slot]
        ) / stds[slot]

        sequence[:, start:end] = np.where(
            present[:, None],
            normalized,
            0.0
        )

    return sequence


# --------------------------------------------------
# Greedy CTC Decoder
# --------------------------------------------------

def greedy_decode(log_probs, classes, blank_index):

    predictions = log_probs.argmax(dim=-1).tolist()

    decoded = []

    previous = None

    for index in predictions:

        if index != previous and index != blank_index:
            decoded.append(classes[index])

        previous = index

    return decoded


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def main():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    data = np.load(DATA_FILE, allow_pickle=False)

    X = data["X"]
    input_lengths = data["input_lengths"]
    targets = data["targets"]
    target_lengths = data["target_lengths"]

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    classes = checkpoint["classes"]
    blank_index = checkpoint["blank_index"]

    means = np.stack([
        checkpoint["mean_hand_1"],
        checkpoint["mean_hand_2"]
    ])

    stds = np.stack([
        checkpoint["std_hand_1"],
        checkpoint["std_hand_2"]
    ])

    model = CTCBiLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_classes=checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\n========== CTC GREEDY DECODING ==========\n")

    total_correct = 0
    total_signs = 0
    exact_matches = 0

    with torch.no_grad():

        for i in range(len(X)):

            length = int(input_lengths[i])

            sequence = normalize_sequence(
                X[i, :length],
                means,
                stds
            )

            input_tensor = torch.tensor(
                sequence,
                dtype=torch.float32
            ).unsqueeze(0).to(DEVICE)

            log_probs = model(
                input_tensor,
                torch.tensor([length])
            )

            log_probs = log_probs[:length, 0, :]

            predicted = greedy_decode(
                log_probs,
                classes,
                blank_index
            )

            start = int(target_lengths[:i].sum())
            end = start + int(target_lengths[i])

            target_indices = targets[start:end]

            expected = [
                classes[int(index)]
                for index in target_indices
            ]

            correct = sum(
                a == b
                for a, b in zip(predicted, expected)
            )

            total_correct += correct
            total_signs += len(expected)

            if predicted == expected:
                exact_matches += 1

            print(f"Recording {i + 1}")
            print("Expected :", " -> ".join(expected))
            print("Predicted:", " -> ".join(predicted))
            print()

    print("========== RESULTS ==========")

    print(
        f"Sign-level positional accuracy: "
        f"{total_correct}/{total_signs} "
        f"({total_correct / total_signs * 100:.2f}%)"
    )

    print(
        f"Exact sequence matches: "
        f"{exact_matches}/{len(X)}"
    )

    print("\n================================\n")


if __name__ == "__main__":
    main()
