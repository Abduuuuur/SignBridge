
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "processed" / "temporal_dataset.npz"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

INPUT_SIZE = 276
HIDDEN_SIZE = 32
NUM_EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001

N_SPLITS = 5
RANDOM_STATE = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 3. LOAD DATASET
# ==========================================

data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"]
lengths = data["lengths"].astype(np.int64)
sequence_ids = data["sequence_ids"]

classes = np.unique(y)
num_classes = len(classes)

label_to_index = {
    label: index for index, label in enumerate(classes)
}

y_encoded = np.array(
    [label_to_index[label] for label in y],
    dtype=np.int64
)

print("\n========== BILSTM 5-FOLD CROSS-VALIDATION ==========")
print(f"Device: {DEVICE}")
print(f"Total recordings: {len(X)}")
print(f"Input shape: {X.shape}")
print(f"Classes: {classes}")

if len(X) != 50:
    raise ValueError(f"Expected 50 recordings, found {len(X)}")

if len(set(sequence_ids.tolist())) != len(sequence_ids):
    raise ValueError("Duplicate sequence IDs detected.")

if X.shape[2] != INPUT_SIZE:
    raise ValueError("Unexpected number of features per frame.")


# ==========================================
# 4. NORMALIZATION
# Fit ONLY on the training fold
# ==========================================

def fit_normalization(X_train, lengths_train):

    means = []
    stds = []

    for start, end, presence_index in [
        (0, 137, 274),
        (137, 274, 275)
    ]:

        observed_features = []

        for sequence, length in zip(X_train, lengths_train):

            valid_frames = sequence[:length]
            hand_present = valid_frames[:, presence_index] > 0.5

            if np.any(hand_present):
                observed_features.append(
                    valid_frames[hand_present, start:end]
                )

        if observed_features:
            observed_features = np.concatenate(
                observed_features,
                axis=0
            )

            mean = observed_features.mean(axis=0)
            std = observed_features.std(axis=0)

            std[std < 1e-6] = 1.0

        else:
            mean = np.zeros(137, dtype=np.float32)
            std = np.ones(137, dtype=np.float32)

        means.append(mean)
        stds.append(std)

    return means, stds


def apply_normalization(X_data, lengths_data, means, stds):

    normalized = X_data.copy()

    for i, length in enumerate(lengths_data):

        for slot, (start, end, presence_index) in enumerate([
            (0, 137, 274),
            (137, 274, 275)
        ]):

            frames = normalized[i, :length]
            hand_present = frames[:, presence_index] > 0.5

            # Normalize only frames where the hand is detected.
            frames[hand_present, start:end] = (
                frames[hand_present, start:end] - means[slot]
            ) / stds[slot]

            # Keep missing-hand frames at zero.
            frames[~hand_present, start:end] = 0.0

    return normalized


# ==========================================
# 5. PYTORCH DATASET
# ==========================================

class SignDataset(Dataset):

    def __init__(self, X_data, lengths_data, labels):

        self.X = torch.tensor(X_data, dtype=torch.float32)
        self.lengths = torch.tensor(lengths_data, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):

        return (
            self.X[index],
            self.lengths[index],
            self.labels[index]
        )


# ==========================================
# 6. BILSTM MODEL
# ==========================================

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_classes=num_classes
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x, lengths):

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# ==========================================
# 7. CROSS-VALIDATION
# ==========================================

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

oof_predictions = np.full(len(X), -1, dtype=np.int64)
oof_confidence = np.zeros(len(X), dtype=np.float32)

fold_accuracies = []

for fold, (train_indices, val_indices) in enumerate(
    skf.split(X, y_encoded),
    start=1
):

    print(f"\n========== FOLD {fold}/{N_SPLITS} ==========")

    set_seed(RANDOM_STATE + fold)

    X_train = X[train_indices]
    X_val = X[val_indices]

    y_train = y_encoded[train_indices]
    y_val = y_encoded[val_indices]

    lengths_train = lengths[train_indices]
    lengths_val = lengths[val_indices]

    print(f"Training recordings: {len(X_train)}")
    print(f"Validation recordings: {len(X_val)}")

    # Fit normalization on this fold's training data only.
    means, stds = fit_normalization(
        X_train,
        lengths_train
    )

    X_train = apply_normalization(
        X_train,
        lengths_train,
        means,
        stds
    )

    X_val = apply_normalization(
        X_val,
        lengths_val,
        means,
        stds
    )

    train_dataset = SignDataset(
        X_train,
        lengths_train,
        y_train
    )

    val_dataset = SignDataset(
        X_val,
        lengths_val,
        y_val
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE + fold)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = BiLSTMClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    # ------------------------------
    # TRAINING
    # ------------------------------

    for epoch in range(NUM_EPOCHS):

        model.train()
        running_loss = 0.0

        for batch_X, batch_lengths, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X, batch_lengths)

            loss = criterion(outputs, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        if (epoch + 1) % 20 == 0:
            print(
                f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
                f"Loss: {average_loss:.4f}"
            )

    # ------------------------------
    # VALIDATION
    # ------------------------------

    model.eval()

    fold_predictions = []
    fold_confidences = []

    with torch.no_grad():

        for batch_X, batch_lengths, _ in val_loader:

            batch_X = batch_X.to(DEVICE)

            outputs = model(batch_X, batch_lengths)

            probabilities = torch.softmax(outputs, dim=1)

            confidence, predictions = torch.max(
                probabilities,
                dim=1
            )

            fold_predictions.extend(
                predictions.cpu().numpy()
            )

            fold_confidences.extend(
                confidence.cpu().numpy()
            )

    fold_predictions = np.array(fold_predictions)
    fold_confidences = np.array(fold_confidences)

    fold_accuracy = accuracy_score(
        y_val,
        fold_predictions
    )

    fold_accuracies.append(fold_accuracy)

    oof_predictions[val_indices] = fold_predictions
    oof_confidence[val_indices] = fold_confidences

    print(f"Fold {fold} Accuracy: {fold_accuracy * 100:.2f}%")


# ==========================================
# 8. FINAL RESULTS
# ==========================================

mean_accuracy = np.mean(fold_accuracies)
std_accuracy = np.std(fold_accuracies)

print("\n========== CROSS-VALIDATION RESULTS ==========")

for i, accuracy in enumerate(fold_accuracies, start=1):
    print(f"Fold {i}: {accuracy * 100:.2f}%")

print(f"\nMean Accuracy: {mean_accuracy * 100:.2f}%")
print(f"Standard Deviation: {std_accuracy * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_encoded,
        oof_predictions,
        labels=np.arange(num_classes),
        target_names=classes,
        zero_division=0
    )
)

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    y_encoded,
    oof_predictions,
    labels=np.arange(num_classes)
)

print(cm)


# ==========================================
# 9. SAVE RESULTS
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

predictions_df = pd.DataFrame({
    "sequence_id": sequence_ids,
    "actual_label": y,
    "predicted_label": classes[oof_predictions],
    "confidence": oof_confidence,
    "correct": y_encoded == oof_predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "bilstm_cv_predictions.csv",
    index=False
)

confusion_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

confusion_df.to_csv(
    OUTPUT_DIR / "bilstm_cv_confusion_matrix.csv"
)

print("\nResults saved:")
print(" - data/processed/bilstm_cv_predictions.csv")
print(" - data/processed/bilstm_cv_confusion_matrix.csv")

print("\nBiLSTM 5-Fold Cross-Validation completed!")
