
import numpy as np


class HandFeatureExtractor:
    """
    Extract numerical features from MediaPipe hand landmarks.

    Each hand contains 21 landmarks with x, y and z coordinates.

    Feature vector:
        63 raw coordinates
        63 normalized coordinates
         6 distances
         5 joint angles
       ------------------
       137 features
    """

    LANDMARK_COUNT = 21

    FINGERTIPS = [4, 8, 12, 16, 20]

    # One angle for each finger
    JOINTS = [
        (1, 2, 3),       # Thumb
        (5, 6, 7),       # Index
        (9, 10, 11),     # Middle
        (13, 14, 15),   # Ring
        (17, 18, 19)    # Little
    ]

    @staticmethod
    def calculate_distance(point_a, point_b):
        """Calculate Euclidean distance between two points."""
        return float(np.linalg.norm(point_a - point_b))

    @staticmethod
    def calculate_angle(point_a, point_b, point_c):
        """
        Calculate the angle ABC in radians.
        The middle point is the vertex.
        """
        vector_a = point_a - point_b
        vector_b = point_c - point_b

        norm_a = np.linalg.norm(vector_a)
        norm_b = np.linalg.norm(vector_b)

        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0

        cosine = np.dot(vector_a, vector_b) / (norm_a * norm_b)
        cosine = np.clip(cosine, -1.0, 1.0)

        return float(np.arccos(cosine))

    def extract(self, landmarks):
        """
        Extract features from one hand.

        landmarks: list of 21 dictionaries containing x, y, z.

        Returns a dictionary containing raw coordinates,
        normalized coordinates, distances, angles and
        the combined 137-value feature vector.
        """

        if len(landmarks) != self.LANDMARK_COUNT:
            raise ValueError("A hand must contain exactly 21 landmarks.")

        points = np.array(
            [
                [point["x"], point["y"], point["z"]]
                for point in landmarks
            ],
            dtype=np.float32
        )

        if not np.all(np.isfinite(points)):
            raise ValueError("Landmarks contain invalid coordinates.")

        # 1. Preserve original coordinates
        raw_coordinates = points.flatten()

        # 2. Normalize coordinates relative to the wrist
        wrist = points[0]

        # Use wrist-to-middle-finger MCP distance as scale
        scale = self.calculate_distance(wrist, points[9])

        if scale < 1e-8:
            scale = 1.0

        normalized_points = (points - wrist) / scale
        normalized_coordinates = normalized_points.flatten()

        # 3. Calculate distances
        # Five fingertip-to-wrist distances
        distances = [
            self.calculate_distance(
                normalized_points[tip],
                normalized_points[0]
            )
            for tip in self.FINGERTIPS
        ]

        # Thumb-to-index fingertip distance
        pinch_distance = self.calculate_distance(
            normalized_points[4],
            normalized_points[8]
        )

        distances.append(pinch_distance)

        # 4. Calculate finger joint angles
        angles = []

        for first, middle, last in self.JOINTS:
            angle = self.calculate_angle(
                normalized_points[first],
                normalized_points[middle],
                normalized_points[last]
            )

            angles.append(angle)

        # 5. Combine everything into one feature vector
        feature_vector = np.concatenate([
            raw_coordinates,
            normalized_coordinates,
            np.array(distances, dtype=np.float32),
            np.array(angles, dtype=np.float32)
        ])

        return {
            "raw_coordinates": raw_coordinates.tolist(),
            "normalized_coordinates": normalized_coordinates.tolist(),
            "distances": distances,
            "angles": angles,
            "feature_vector": feature_vector.tolist()
        }
