
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_FILE = PROJECT_ROOT / "data" / "processed" / "dataset_report.csv"

if not REPORT_FILE.exists():
    print("Dataset report not found. Run analyze_dataset.py first.")
    exit()

df = pd.read_csv(REPORT_FILE)

# Keep only technically valid recordings
valid_df = df[df["valid"] == True].copy()

if valid_df.empty:
    print("No valid recordings available.")
    exit()
recording_names = [
    f"Recording {i + 1}"
    for i in range(len(valid_df))
]

# Technical test data: these charts assess recording quality,
# not actual LSF recognition performance.
print(f"Visualizing {len(valid_df)} valid technical test recordings.")

# Chart 1: Recording duration
# Chart 1: Recording duration
plt.figure(figsize=(9, 5))

plt.bar(recording_names, valid_df["duration_seconds"])

plt.title("Recording Duration")
plt.xlabel("Recording")
plt.ylabel("Duration (seconds)")

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Chart 2: Hand detection rate
plt.figure(figsize=(9, 5))
plt.bar(valid_df["sequence_id"], recording_names)
plt.axhline(y=75, linestyle="--", label="75% reference")
plt.title("Hand Detection Rate")
plt.xlabel("Sequence")
plt.ylabel("Detection Rate (%)")
plt.ylim(0, 100)
plt.legend()
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Chart 3: Number of frames
plt.figure(figsize=(9, 5))
plt.bar(valid_df["sequence_id"], recording_names)
plt.title("Frames Collected per Recording")
plt.xlabel("Sequence")
plt.ylabel("Number of Frames")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
