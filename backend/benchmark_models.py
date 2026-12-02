
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

RF_PATH = ROOT_DIR / "saved_models" / "random_forest_baseline.joblib"
BILSTM_PATH = ROOT_DIR / "saved_models" / "bilstm_baseline.pth"

SPLIT_PATH = ROOT_DIR / "data" / "processed" / "temporal_train_test_split.npz"

DEVICE = torch.device("cpu")

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100


# ==========================================
# 2. RANDOM FOREST BENCHMARK
# ==========================================

print("\n========== RANDOM FOREST BENCHMARK ==========")

rf_checkpoint = joblib.load(RF_PATH)
rf_model = rf_checkpoint["model"]

# Use one real test recording.
rf_data = np.load(
    ROOT_DIR / "data" / "processed" / "ml_train_test_split.npz",
    allow_pickle=True
)

rf_sample = rf_data["X_test"][:1]

# Warm-up
for _ in range(WARMUP_RUNS):
    rf_model.predict(rf_sample)

# Measure prediction time
rf_times = []

for _ in range(BENCHMARK_RUNS):

    start = time.perf_counter()

    rf_model.predict(rf_sample)

    end = time.perf_counter()

    rf_times.append((end - start) * 1000)

rf_avg_time = np.mean(rf_times)
rf_size_mb = RF_PATH.stat().st_size / (1024 * 1024)

print(f"Model size: {rf_size_mb:.4f} MB")
print(f"Average prediction time: {rf_avg_time:.4f} ms")
print(f"Predictions per second: {1000 / rf_avg_time:.2f}")


# ==========================================
# 3. BILSTM MODEL DEFINITION
# ==========================================

class BiLSTMClassifier(nn.Module):

    def __init__(
        self,
        input_size=276,
        hidden_size=32,
        num_classes=5
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(hidden_size * 2, num_classes)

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

        return self.classifier(combined)


# ==========================================
# 4. LOAD BILSTM MODEL
# ==========================================

print("\n========== BILSTM BENCHMARK ==========")

checkpoint = torch.load(
    BILSTM_PATH,
    map_location=DEVICE,
    weights_only=False
)
print("Checkpoint keys:", checkpoint.keys())

classes = checkpoint["classes"]

model = BiLSTMClassifier(
    input_size=checkpoint["input_size"],
    hidden_size=checkpoint["hidden_size"],
    num_classes=len(classes)
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# Load one real test recording.
temporal_data = np.load(
    SPLIT_PATH,
    allow_pickle=True
)

X_sample = temporal_data["X_test"][:1].astype(np.float32)
sample_length = temporal_data["lengths_test"][:1]

# Apply the training normalization saved in the checkpoint.
means = [
    checkpoint["mean_hand_1"],
    checkpoint["mean_hand_2"]
]

stds = [
    checkpoint["std_hand_1"],
    checkpoint["std_hand_2"]
]

normalized = X_sample.copy()

for start, end, presence_index, slot in [
    (0, 137, 274, 0),
    (137, 274, 275, 1)
]:

    length = int(sample_length[0])

    frames = normalized[0, :length]
    present = frames[:, presence_index] > 0.5

    frames[present, start:end] = (
        frames[present, start:end] - means[slot]
    ) / stds[slot]

    frames[~present, start:end] = 0.0

bilstm_sample = torch.tensor(
    normalized,
    dtype=torch.float32,
    device=DEVICE
)

bilstm_length = torch.tensor(
    sample_length,
    dtype=torch.long
)

# Warm-up
with torch.inference_mode():

    for _ in range(WARMUP_RUNS):
        model(bilstm_sample, bilstm_length)

# Measure prediction time
bilstm_times = []

with torch.inference_mode():

    for _ in range(BENCHMARK_RUNS):

        start = time.perf_counter()

        model(bilstm_sample, bilstm_length)

        end = time.perf_counter()

        bilstm_times.append((end - start) * 1000)

bilstm_avg_time = np.mean(bilstm_times)
bilstm_size_mb = BILSTM_PATH.stat().st_size / (1024 * 1024)

print(f"Model size: {bilstm_size_mb:.4f} MB")
print(f"Average prediction time: {bilstm_avg_time:.4f} ms")
print(f"Predictions per second: {1000 / bilstm_avg_time:.2f}")


# ==========================================
# 5. FINAL COMPARISON
# ==========================================

print("\n========== FINAL MODEL COMPARISON ==========")

comparison = pd.DataFrame({
    "Metric": [
        "Model Size (MB)",
        "Average Inference Time (ms)",
        "Predictions Per Second"
    ],
    "Random Forest": [
        rf_size_mb,
        rf_avg_time,
        1000 / rf_avg_time
    ],
    "BiLSTM": [
        bilstm_size_mb,
        bilstm_avg_time,
        1000 / bilstm_avg_time
    ]
})

print(comparison.to_string(index=False))

comparison.to_csv(
    ROOT_DIR / "data" / "processed" / "model_benchmark.csv",
    index=False
)

print("\nComparison saved to:")
print("data/processed/model_benchmark.csv")
