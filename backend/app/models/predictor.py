
from pathlib import Path

import numpy as np
import torch

from app.models.bilstm import BiLSTMClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_FILE = PROJECT_ROOT / "saved_models" / "bilstm_baseline.pth"


class SignPredictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"BiLSTM model not found: {MODEL_FILE}"
            )

        checkpoint = torch.load(
            MODEL_FILE,
            map_location=self.device,
            weights_only=False
        )

        self.classes = checkpoint["classes"]

        self.input_size = checkpoint["input_size"]
        self.hidden_size = checkpoint["hidden_size"]
        self.num_classes = checkpoint["num_classes"]

        self.means = np.asarray([
            checkpoint["mean_hand_1"],
            checkpoint["mean_hand_2"]
        ], dtype=np.float32)

        self.stds = np.asarray([
            checkpoint["std_hand_1"],
            checkpoint["std_hand_2"]
        ], dtype=np.float32)

        self.model = BiLSTMClassifier(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_classes=self.num_classes
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("BiLSTM model loaded successfully!")

    def normalize(self, sequence):

        X = np.asarray(
            sequence,
            dtype=np.float32
        ).copy()

        if X.ndim != 2 or X.shape[1] != 276:
            raise ValueError(
                "Expected sequence shape (frames, 276)."
            )

        if not np.isfinite(X).all():
            raise ValueError("Sequence contains invalid values.")

        for slot in range(2):

            start = slot * 137
            end = start + 137
            presence_index = 274 + slot

            X[:, start:end] = (
                X[:, start:end] - self.means[slot]
            ) / self.stds[slot]

            present = X[:, presence_index] >= 0.5

            X[:, start:end] = np.where(
                present[:, None],
                X[:, start:end],
                0.0
            )

        return X

    def predict(self, sequence):

        X = self.normalize(sequence)

        if len(X) < 1:
            raise ValueError("Sequence is empty.")

        X_tensor = torch.tensor(
            X,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        lengths = torch.tensor(
            [len(X)],
            dtype=torch.long
        )

        with torch.no_grad():

            outputs = self.model(
                X_tensor,
                lengths
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted_index = (
                probabilities.max(dim=1)
            )

        index = predicted_index.item()

        return {
            "label": self.classes[index],
            "confidence": round(
                confidence.item() * 100,
                2
            ),
            "probabilities": {
                label: round(
                    probabilities[0, i].item() * 100,
                    2
                )
                for i, label in enumerate(self.classes)
            }
        }
