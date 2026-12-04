
def calculate_edit_distance(reference, hypothesis):
    """
    Calculate substitutions, deletions and insertions
    using Levenshtein distance.
    """

    rows = len(reference) + 1
    cols = len(hypothesis) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            if reference[i - 1] == hypothesis[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,       # Deletion
                dp[i][j - 1] + 1,       # Insertion
                dp[i - 1][j - 1] + cost # Match/substitution
            )

    return dp[-1][-1]


def calculate_wer(reference, hypothesis):

    if not reference:
        return 0.0 if not hypothesis else float("inf")

    errors = calculate_edit_distance(
        reference,
        hypothesis
    )

    return errors / len(reference)

import numpy as np
import torch

from pathlib import Path
from app.models.ctc_bilstm import CTCBiLSTM


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ctc_dataset.npz"
MODEL_FILE = PROJECT_ROOT / "saved_models" / "ctc_bilstm_baseline.pth"

HAND_FEATURES = 137

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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


def greedy_decode(log_probs, classes, blank_index):

    predictions = log_probs.argmax(dim=-1).tolist()

    decoded = []
    previous = None

    for index in predictions:

        if index != previous and index != blank_index:
            decoded.append(classes[index])

        previous = index

    return decoded


def main():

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

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_errors = 0
    total_signs = 0

    print("\n========== CTC WER EVALUATION ==========\n")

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

            expected = [
                classes[int(index)]
                for index in targets[start:end]
            ]

            errors = calculate_edit_distance(
                expected,
                predicted
            )

            wer = calculate_wer(
                expected,
                predicted
            )

            total_errors += errors
            total_signs += len(expected)

            print(f"Recording {i + 1}")
            print("Reference :", " -> ".join(expected))
            print("Prediction:", " -> ".join(predicted))
            print(f"Edit errors: {errors}")
            print(f"WER: {wer * 100:.2f}%")
            print()

    overall_wer = total_errors / total_signs

    print("========== FINAL RESULTS ==========")
    print(f"Total reference signs: {total_signs}")
    print(f"Total edit errors: {total_errors}")
    print(f"Overall WER: {overall_wer * 100:.2f}%")
    print("===================================\n")


if __name__ == "__main__":
    main()
