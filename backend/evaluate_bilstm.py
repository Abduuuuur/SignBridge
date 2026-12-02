
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "temporal_train_test_split.npz"
)

MODEL_FILE = (
    PROJECT_ROOT / "saved_models" / "bilstm_baseline.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class BiLSTMClassifier(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, X, lengths):

        packed_input = pack_padded_sequence(
            X,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed_input)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.classifier(combined)


def apply_normalization(X, means, stds):

    X_normalized = X.astype(np.float32).copy()

    for slot in range(2):

        start = slot * 137
        end = start + 137
        presence_index = 274 + slot

        X_normalized[:, :, start:end] = (
            X_normalized[:, :, start:end] - means[slot]
        ) / stds[slot]

        present = (
            X_normalized[:, :, presence_index] >= 0.5
        )

        X_normalized[:, :, start:end] = np.where(
            present[:, :, None],
            X_normalized[:, :, start:end],
            0.0
        )

    return X_normalized


def main():

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    # Load test dataset
    with np.load(DATA_FILE, allow_pickle=False) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]
        lengths_test = data["lengths_test"]
        ids_test = data["ids_test"]

    # Load model checkpoint
    checkpoint = torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=False
    )

    classes = np.asarray(checkpoint["classes"])

    # Use normalization statistics from training only
    means = np.stack([
        checkpoint["mean_hand_1"],
        checkpoint["mean_hand_2"]
    ])

    stds = np.stack([
        checkpoint["std_hand_1"],
        checkpoint["std_hand_2"]
    ])

    X_test = apply_normalization(
        X_test,
        means,
        stds
    )

    X_test_tensor = torch.tensor(
        X_test,
        dtype=torch.float32,
        device=DEVICE
    )

    lengths_tensor = torch.tensor(
        lengths_test,
        dtype=torch.long
    )

    # Reconstruct the trained model
    model = BiLSTMClassifier(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_classes=checkpoint["num_classes"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Predictions
    with torch.inference_mode():

        logits = model(
            X_test_tensor,
            lengths_tensor
        )

        probabilities = torch.softmax(logits, dim=1)

        predicted_indices = logits.argmax(dim=1)

        predicted_labels = classes[
            predicted_indices.cpu().numpy()
        ]

        confidence = probabilities.max(dim=1).values.cpu().numpy()

    # Evaluation
    accuracy = accuracy_score(
        y_test,
        predicted_labels
    )

    print("\n========== BILSTM EVALUATION ==========\n")

    print("Device:", DEVICE)
    print("Testing recordings:", len(X_test))
    print("Features per frame:", X_test.shape[2])

    print("\nTest accuracy:", f"{accuracy * 100:.2f}%")

    print("\nClassification report:\n")

    print(classification_report(
        y_test,
        predicted_labels,
        labels=classes,
        target_names=classes,
        zero_division=0
    ))

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predicted_labels,
        labels=classes
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    )

    matrix_df.index.name = "Actual"
    matrix_df.columns.name = "Predicted"

    print("Confusion matrix:\n")
    print(matrix_df)

    # Save predictions
    predictions_df = pd.DataFrame({
        "sequence_id": ids_test,
        "actual_label": y_test,
        "predicted_label": predicted_labels,
        "confidence": confidence,
        "correct": y_test == predicted_labels
    })

    predictions_path = (
        OUTPUT_DIR / "bilstm_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    matrix_path = (
        OUTPUT_DIR / "bilstm_confusion_matrix.csv"
    )

    matrix_df.to_csv(matrix_path)

    print("\nPredictions saved to:", predictions_path)
    print("Confusion matrix saved to:", matrix_path)

    print("\n========== EVALUATION COMPLETE ==========\n")


if __name__ == "__main__":
    main()
