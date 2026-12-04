
import json
import math
from pathlib import Path
from datetime import datetime, timezone


class DatasetService:
    MIN_FRAMES = 10
    FEATURES_COUNT = 137
    LANDMARKS_COUNT = 21

    def __init__(self):
        self.project_root = Path(__file__).resolve().parents[3]
        self.dataset_dir = self.project_root / "data" / "processed"
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_file = self.dataset_dir / "sequences.jsonl"
        self.continuous_dataset_file = (
        self.dataset_dir / "continuous_sequences.jsonl"
        )

    def validate_sequence(self, label: str, signer_id: str, frames: list):
        if not label or not label.strip():
            raise ValueError("Label cannot be empty.")

        if not signer_id or not signer_id.strip():
            raise ValueError("Signer ID cannot be empty.")

        if not isinstance(frames, list) or len(frames) < self.MIN_FRAMES:
            raise ValueError(
                f"A sequence must contain at least {self.MIN_FRAMES} frames."
            )

        detected_hands = 0
        previous_timestamp = -1

        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise ValueError(f"Frame {frame_index} must be an object.")

            timestamp = frame.get("timestamp")

            if (
                not isinstance(timestamp, (int, float))
                or isinstance(timestamp, bool)
                or not math.isfinite(timestamp)
                or timestamp < 0
            ):
                raise ValueError(
                    f"Frame {frame_index} has an invalid timestamp."
                )

            if timestamp < previous_timestamp:
                raise ValueError("Frame timestamps must be chronological.")

            previous_timestamp = timestamp

            hands = frame.get("hands")

            if not isinstance(hands, list):
                raise ValueError(
                    f"Frame {frame_index} must contain a hands list."
                )

            if len(hands) > 2:
                raise ValueError(
                    f"Frame {frame_index} contains more than two hands."
                )

            for hand_index, hand in enumerate(hands):
                detected_hands += 1

                features = hand.get("features")
                if not isinstance(features, list) or len(features) != self.FEATURES_COUNT:
                    raise ValueError(
                        f"Frame {frame_index}, hand {hand_index}: "
                        f"features must contain exactly {self.FEATURES_COUNT} values."
                    )

                for value in features:
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                    ):
                        raise ValueError(
                            f"Frame {frame_index}, hand {hand_index}: "
                            "features must contain only finite numbers."
                        )

                landmarks = hand.get("landmarks")
                if not isinstance(landmarks, list) or len(landmarks) != self.LANDMARKS_COUNT:
                    raise ValueError(
                        f"Frame {frame_index}, hand {hand_index}: "
                        f"landmarks must contain exactly {self.LANDMARKS_COUNT} points."
                    )

                for point in landmarks:
                    if not isinstance(point, dict):
                        raise ValueError("Each landmark must be an object.")

                    for coordinate in ("x", "y", "z"):
                        value = point.get(coordinate)

                        if (
                            not isinstance(value, (int, float))
                            or isinstance(value, bool)
                            or not math.isfinite(value)
                        ):
                            raise ValueError(
                                f"Invalid landmark coordinate: {coordinate}."
                            )

        if detected_hands == 0:
            raise ValueError("No hands were detected in this sequence.")

    def save_sequence(
        self,
        label: str,
        signer_id: str,
        session_id: str,
        frames: list
    ):
        self.validate_sequence(label, signer_id, frames)

        sequence = {
            "sequence_id": datetime.now(timezone.utc).strftime(
                "seq_%Y%m%d_%H%M%S_%f"
            ),
            "label": label.strip().upper(),
            "signer_id": signer_id.strip(),
            "session_id": session_id.strip(),
            "frame_count": len(frames),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "frames": frames
        }

        with open(self.dataset_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(sequence) + "\n")

        return sequence["sequence_id"]
    def validate_continuous_sequence(
        self,
        signer_id: str,
        session_id: str,
        frames: list
    ):
        if not signer_id or not signer_id.strip():
            raise ValueError("Signer ID cannot be empty.")

        if not session_id or not session_id.strip():
            raise ValueError("Session ID cannot be empty.")

        if not isinstance(frames, list) or len(frames) < self.MIN_FRAMES:
            raise ValueError(
                f"A continuous sequence must contain at least {self.MIN_FRAMES} frames."
            )

        previous_timestamp = -1
        detected_hands = 0

        for frame_index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise ValueError(f"Frame {frame_index} must be an object.")

            timestamp = frame.get("timestamp")

            if (
                not isinstance(timestamp, (int, float))
                or isinstance(timestamp, bool)
                or not math.isfinite(timestamp)
                or timestamp < previous_timestamp
            ):
                raise ValueError(
                    f"Frame {frame_index} has an invalid or non-chronological timestamp."
                )

            previous_timestamp = timestamp

            hands = frame.get("hands")

            if not isinstance(hands, list) or len(hands) > 2:
                raise ValueError(
                    f"Frame {frame_index} must contain a hands list with at most two hands."
                )

            for hand_index, hand in enumerate(hands):
                detected_hands += 1

                features = hand.get("features")
                if not isinstance(features, list) or len(features) != self.FEATURES_COUNT:
                    raise ValueError(
                        f"Frame {frame_index}, hand {hand_index}: "
                        f"features must contain exactly {self.FEATURES_COUNT} values."
                    )

                for value in features:
                    if (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                    ):
                        raise ValueError("Hand features must contain only finite numbers.")

                landmarks = hand.get("landmarks")
                if not isinstance(landmarks, list) or len(landmarks) != self.LANDMARKS_COUNT:
                    raise ValueError(
                        f"Frame {frame_index}, hand {hand_index}: "
                        f"landmarks must contain exactly {self.LANDMARKS_COUNT} points."
                    )

                for point in landmarks:
                    if not isinstance(point, dict):
                        raise ValueError("Each landmark must be an object.")

                    for coordinate in ("x", "y", "z"):
                        value = point.get(coordinate)

                        if (
                            not isinstance(value, (int, float))
                            or isinstance(value, bool)
                            or not math.isfinite(value)
                        ):
                            raise ValueError(
                                f"Invalid landmark coordinate: {coordinate}."
                            )

        if detected_hands == 0:
            raise ValueError("No hands were detected in this sequence.")


    def save_continuous_sequence(
        self,
        signer_id: str,
        session_id: str,
        frames: list
    ):
        self.validate_continuous_sequence(signer_id, session_id, frames)

        sequence = {
            "sequence_id": datetime.now(timezone.utc).strftime(
                "continuous_%Y%m%d_%H%M%S_%f"
            ),
            "signer_id": signer_id.strip(),
            "session_id": session_id.strip(),
            "frame_count": len(frames),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "frames": frames,
            "annotations": []
        }

        with open(
            self.continuous_dataset_file,
            "a",
            encoding="utf-8"
        ) as file:
            file.write(json.dumps(sequence) + "\n")

        return sequence["sequence_id"]

    def get_continuous_sequences(self):
        sequences = []

        if not self.continuous_dataset_file.exists():
            return sequences

        with open(self.continuous_dataset_file, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    sequences.append(json.loads(line))

        return sequences


    def update_continuous_annotations(
        self,
        sequence_id: str,
        annotations: list
    ):
        sequences = self.get_continuous_sequences()
        sequence_found = False

        for sequence in sequences:
            if sequence["sequence_id"] == sequence_id:
                frame_count = sequence["frame_count"]

                for annotation in annotations:
                    label = annotation.get("label")
                    start = annotation.get("start_frame")
                    end = annotation.get("end_frame")

                    if not isinstance(label, str) or not label.strip():
                        raise ValueError("Annotation label cannot be empty.")

                    if (
                        not isinstance(start, int)
                        or isinstance(start, bool)
                        or not isinstance(end, int)
                        or isinstance(end, bool)
                    ):
                        raise ValueError("Frame boundaries must be integers.")

                    if start < 0 or end < start or end >= frame_count:
                        raise ValueError("Invalid annotation frame boundaries.")

                sequence["annotations"] = annotations
                sequence_found = True
                break

        if not sequence_found:
            raise ValueError("Continuous sequence not found.")

        with open(self.continuous_dataset_file, "w", encoding="utf-8") as file:
            for sequence in sequences:
                file.write(json.dumps(sequence) + "\n")

        return sequence_id
