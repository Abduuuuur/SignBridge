
from pathlib import Path

import mediapipe as mp
import numpy as np


# Locate the model independently of the terminal's working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "assets" / "hand_landmarker.task"


class HandDetector:
    def __init__(self, max_hands: int = 2):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {MODEL_PATH}"
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.landmarker = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int):
        """
        Detect hands in an RGB image.

        Returns a list of hands, each containing 21 landmarks.
        """
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        hands = []

        for index, hand_landmarks in enumerate(result.hand_landmarks):
            points = []

            for landmark in hand_landmarks:
                points.append({
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z
                })

            handedness = "Unknown"

            if index < len(result.handedness):
                handedness = result.handedness[index][0].category_name

            hands.append({
                "handedness": handedness,
                "landmarks": points
            })

        return hands

    def close(self):
        self.landmarker.close()
