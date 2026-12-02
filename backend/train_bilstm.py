
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from app.models.bilstm import BiLSTMClassifier

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "temporal_train_test_split.npz"
)

MODEL_DIR = PROJECT_ROOT / "saved_models"
MODEL_FILE = MODEL_DIR / "bilstm_baseline.pth"

INPUT_SIZE = 276
HAND_FEATURES = 137
HIDDEN_SIZE = 32
NUM_EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001

SEED = 42


# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Normalization
# --------------------------------------------------

def fit_normalization(X_train, lengths_train):
    """
    Calculate normalization statistics using
    observed training hand features only.

    Slot 1: features 0-136
    Slot 2: features 137-273
    """

    means = []
    stds = []

    for slot in range(2):

        start = slot * HAND_FEATURES
        end = start + HAND_FEATURES
        presence_index = 274 + slot

        observed_features = []

        for i, length in enumerate(lengths_train):

            sequence = X_train[i, :length, :]

            present = sequence[:, presence_index] >= 0.5

            if present.any():
                observed_features.append(
                    sequence[present, start:end]
                )

        if observed_features:
            values = np.concatenate(
                observed_features,
                axis=0
            )

            mean = values.mean(axis=0)
            std = values.std(axis=0)

            # Avoid division by zero
            std[std < 1e-6] = 1.0

        else:
            mean = np.zeros(HAND_FEATURES)
            std = np.ones(HAND_FEATURES)

        means.append(mean)
        stds.append(std)

    return np.asarray(means), np.asarray(stds)


def apply_normalization(X, means, stds):
    """
    Normalize hand features while keeping
    missing-hand and padding values at zero.
    """

    X_normalized = X.astype(np.float32).copy()

    for slot in range(2):

        start = slot * HAND_FEATURES
        end = start + HAND_FEATURES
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


# --------------------------------------------------
# PyTorch Dataset
# --------------------------------------------------

class SignDataset(Dataset):

    def __init__(self, X, lengths, labels):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.lengths = torch.tensor(
            lengths,
            dtype=torch.long
        )

        self.labels = torch.tensor(
            labels,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.X[index],
            self.lengths[index],
            self.labels[index]
        )


# --------------------------------------------------
# BiLSTM Architecture
# --------------------------------------------------

# --------------------------------------------------
# Training
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Temporal split not found: {INPUT_FILE}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load training data
    with np.load(INPUT_FILE, allow_pickle=False) as data:

        X_train = data["X_train"]
        y_train = data["y_train"]
        lengths_train = data["lengths_train"]

        feature_names = data["feature_names"]

    print("\n========== BILSTM TRAINING ==========\n")

    print("Device:", DEVICE)
    print("Training recordings:", len(X_train))
    print("Input shape:", X_train.shape)

    if X_train.shape[2] != INPUT_SIZE:
        raise ValueError("Expected 276 features per frame.")

    if not np.isfinite(X_train).all():
        raise ValueError("Invalid values in training dataset.")

    # Encode labels
    classes = np.unique(y_train)

    if len(classes) != 5:
        raise ValueError("Expected exactly five sign classes.")

    label_to_index = {
        label: index
        for index, label in enumerate(classes)
    }

    y_train_encoded = np.array([
        label_to_index[label]
        for label in y_train
    ])

    # Fit normalization on training set only
    means, stds = fit_normalization(
        X_train,
        lengths_train
    )

    X_train = apply_normalization(
        X_train,
        means,
        stds
    )

    dataset = SignDataset(
        X_train,
        lengths_train,
        y_train_encoded
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Create model
    model = BiLSTMClassifier(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_classes=len(classes)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    print("\nModel architecture:")
    print(model)

    print("\nStarting training...\n")

    # Training loop
    for epoch in range(NUM_EPOCHS):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_X, batch_lengths, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(
                batch_X,
                batch_lengths
            )

            loss = criterion(outputs, batch_y)

            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(batch_y)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == batch_y
            ).sum().item()

            total += len(batch_y)

        average_loss = total_loss / total
        train_accuracy = correct / total * 100

        if (
            (epoch + 1) % 10 == 0
            or epoch == 0
        ):

            print(
                f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
                f"Loss: {average_loss:.4f} "
                f"Train Accuracy: {train_accuracy:.2f}%"
            )

    # Save the trained model
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_classes": len(classes),
        "classes": classes.tolist(),
        "mean_hand_1": means[0],
        "std_hand_1": stds[0],
        "mean_hand_2": means[1],
        "std_hand_2": stds[1],
        "feature_names": feature_names.tolist()
    }

    torch.save(checkpoint, MODEL_FILE)

    print("\nModel saved to:", MODEL_FILE)

    print("\n========== TRAINING COMPLETE ==========\n")


if __name__ == "__main__":
    main()
