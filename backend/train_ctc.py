
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from app.models.ctc_bilstm import CTCBiLSTM


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ctc_train_val_test_split.npz"
)

MODEL_DIR = PROJECT_ROOT / "saved_models"
MODEL_FILE = MODEL_DIR / "ctc_bilstm_baseline.pth"

INPUT_SIZE = 276
HAND_FEATURES = 137
HIDDEN_SIZE = 64
NUM_CLASSES = 6

NUM_EPOCHS = 100
BATCH_SIZE = 2
LEARNING_RATE = 0.001

SEED = 42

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

def fit_normalization(X, lengths):

    means = []
    stds = []

    for slot in range(2):

        start = slot * HAND_FEATURES
        end = start + HAND_FEATURES
        presence_index = 274 + slot

        observed_features = []

        for i, length in enumerate(lengths):

            sequence = X[i, :length]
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

            std[std < 1e-6] = 1.0

        else:

            mean = np.zeros(HAND_FEATURES)
            std = np.ones(HAND_FEATURES)

        means.append(mean)
        stds.append(std)

    return np.asarray(means), np.asarray(stds)


def apply_normalization(X, means, stds):

    X = X.astype(np.float32).copy()

    for slot in range(2):

        start = slot * HAND_FEATURES
        end = start + HAND_FEATURES
        presence_index = 274 + slot

        present = X[:, :, presence_index] >= 0.5

        normalized = (
            X[:, :, start:end] - means[slot]
        ) / stds[slot]

        X[:, :, start:end] = np.where(
            present[:, :, None],
            normalized,
            0.0
        )

    return X


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class CTCDataset(Dataset):

    def __init__(
        self,
        X,
        input_lengths,
        targets,
        target_lengths
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.input_lengths = torch.tensor(
            input_lengths,
            dtype=torch.long
        )

        self.targets = torch.tensor(
            targets,
            dtype=torch.long
        )

        self.target_lengths = torch.tensor(
            target_lengths,
            dtype=torch.long
        )

        self.offsets = torch.cat([
            torch.tensor([0], dtype=torch.long),
            torch.cumsum(self.target_lengths, dim=0)
        ])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        target_start = int(self.offsets[index])
        target_end = int(self.offsets[index + 1])

        return (
            self.X[index],
            self.input_lengths[index],
            self.targets[target_start:target_end],
            self.target_lengths[index]
        )


def collate_batch(batch):

    X, input_lengths, targets, target_lengths = zip(*batch)

    return (
        torch.stack(X),
        torch.stack(input_lengths),
        torch.cat(targets),
        torch.stack(target_lengths)
    )


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def calculate_loss(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_recordings = 0

    with torch.no_grad():

        for batch_X, batch_input_lengths, batch_targets, batch_target_lengths in loader:

            batch_X = batch_X.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            log_probs = model(
                batch_X,
                batch_input_lengths
            )

            loss = criterion(
                log_probs,
                batch_targets,
                batch_input_lengths,
                batch_target_lengths
            )

            if not torch.isfinite(loss):
                raise ValueError("Non-finite validation loss detected.")

            total_loss += loss.item() * len(batch_X)
            total_recordings += len(batch_X)

    return total_loss / total_recordings


# --------------------------------------------------
# Training
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Split dataset not found: {INPUT_FILE}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(INPUT_FILE, allow_pickle=False) as data:

        X_train = data["X_train"]
        input_lengths_train = data["input_lengths_train"]
        targets_train = data["targets_train"]
        target_lengths_train = data["target_lengths_train"]

        X_val = data["X_val"]
        input_lengths_val = data["input_lengths_val"]
        targets_val = data["targets_val"]
        target_lengths_val = data["target_lengths_val"]

        classes = data["classes"]
        blank_index = int(data["blank_index"])
        feature_names = data["feature_names"]

    print("\n========== CTC BILSTM TRAINING ==========\n")

    print("Device:", DEVICE)
    print("Training recordings:", len(X_train))
    print("Validation recordings:", len(X_val))
    print("Training targets:", len(targets_train))
    print("Validation targets:", len(targets_val))
    print("Vocabulary:", classes.tolist())
    print("Blank index:", blank_index)

    if X_train.shape[2] != INPUT_SIZE:
        raise ValueError("Expected 276 features per frame.")

    if len(classes) != 5:
        raise ValueError("Expected five sign classes.")

    if blank_index != 5:
        raise ValueError("Expected CTC blank index 5.")

    if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
        raise ValueError("Invalid feature values.")

    if len(input_lengths_train) != len(X_train):
        raise ValueError("Invalid training input lengths.")

    if len(input_lengths_val) != len(X_val):
        raise ValueError("Invalid validation input lengths.")

    if target_lengths_train.sum() != len(targets_train):
        raise ValueError("Invalid training targets.")

    if target_lengths_val.sum() != len(targets_val):
        raise ValueError("Invalid validation targets.")

    # Fit normalization ONLY on training recordings.
    means, stds = fit_normalization(
        X_train,
        input_lengths_train
    )

    X_train = apply_normalization(
        X_train,
        means,
        stds
    )

    X_val = apply_normalization(
        X_val,
        means,
        stds
    )

    train_dataset = CTCDataset(
        X_train,
        input_lengths_train,
        targets_train,
        target_lengths_train
    )

    val_dataset = CTCDataset(
        X_val,
        input_lengths_val,
        targets_val,
        target_lengths_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch
    )

    model = CTCBiLSTM(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    criterion = nn.CTCLoss(
        blank=blank_index,
        zero_infinity=True
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    best_val_loss = float("inf")
    best_epoch = 0

    print("\nModel architecture:")
    print(model)

    print("\nStarting training...\n")

    for epoch in range(NUM_EPOCHS):

        model.train()

        total_loss = 0.0
        total_recordings = 0

        for batch_X, batch_input_lengths, batch_targets, batch_target_lengths in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()

            log_probs = model(
                batch_X,
                batch_input_lengths
            )

            loss = criterion(
                log_probs,
                batch_targets,
                batch_input_lengths,
                batch_target_lengths
            )

            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss detected.")

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(batch_X)
            total_recordings += len(batch_X)

        train_loss = total_loss / total_recordings

        val_loss = calculate_loss(
            model,
            val_loader,
            criterion
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch + 1

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "input_size": INPUT_SIZE,
                "hidden_size": HIDDEN_SIZE,
                "num_classes": NUM_CLASSES,
                "classes": classes.tolist(),
                "blank_index": blank_index,
                "mean_hand_1": means[0],
                "std_hand_1": stds[0],
                "mean_hand_2": means[1],
                "std_hand_2": stds[1],
                "feature_names": feature_names.tolist(),
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss
            }

            torch.save(checkpoint, MODEL_FILE)

        if epoch == 0 or (epoch + 1) % 10 == 0:

            print(
                f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f}"
            )

    print("\n========== TRAINING COMPLETE ==========")
    print("Best epoch:", best_epoch)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Best model saved to:", MODEL_FILE)
    print("=======================================\n")


if __name__ == "__main__":
    main()
