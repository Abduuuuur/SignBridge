
from app.services.dataset_service import DatasetService

dataset = DatasetService()

sample_frames = [
    {
        "timestamp": 0,
        "hands": [
            {
                "handedness": "Right",
                "features": [0.1] * 137
            }
        ]
    },
    {
        "timestamp": 100,
        "hands": [
            {
                "handedness": "Right",
                "features": [0.2] * 137
            }
        ]
    }
]

sequence_id = dataset.save_sequence(
    label="TEST",
    signer_id="person_01",
    session_id="session_01",
    frames=sample_frames
)

print("Sequence saved:", sequence_id)
