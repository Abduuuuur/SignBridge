
from app.vision.feature_extractor import HandFeatureExtractor


# Create sample landmarks for testing
sample_landmarks = []

for i in range(21):
    sample_landmarks.append({
        "x": 0.3 + i * 0.01,
        "y": 0.4 + i * 0.015,
        "z": -i * 0.002
    })


extractor = HandFeatureExtractor()

features = extractor.extract(sample_landmarks)

print("FEATURE EXTRACTION TEST")
print("-----------------------")

print("Raw coordinates:", len(features["raw_coordinates"]))
print("Normalized coordinates:", len(features["normalized_coordinates"]))
print("Distances:", len(features["distances"]))
print("Angles:", len(features["angles"]))

print("Total features:", len(features["feature_vector"]))

print("\nFeature vector:")
print(features["feature_vector"])

print("\nFeature extraction successful!")
