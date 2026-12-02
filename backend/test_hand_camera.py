
import cv2
import time
import mediapipe as mp

from app.vision.hand_detector import HandDetector


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def main():
    detector = HandDetector(max_hands=2)
    camera = cv2.VideoCapture(1)

    if not camera.isOpened():
        print("Could not open webcam.")
        detector.close()
        return

    print("Hand detection started. Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            # OpenCV uses BGR; MediaPipe expects RGB.
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            timestamp_ms = int(time.monotonic() * 1000)

            hands = detector.detect(frame_rgb, timestamp_ms)

            height, width, _ = frame.shape

            for hand in hands:
                landmarks = hand["landmarks"]

                pixel_points = []

                for point in landmarks:
                    x = int(point["x"] * width)
                    y = int(point["y"] * height)
                    pixel_points.append((x, y))

                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                for start, end in CONNECTIONS:
                    cv2.line(
                        frame,
                        pixel_points[start],
                        pixel_points[end],
                        (255, 0, 0),
                        2
                    )

                cv2.putText(
                    frame,
                    hand["handedness"],
                    pixel_points[0],
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            cv2.putText(
                frame,
                f"Hands detected: {len(hands)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("SignBridge - Hand Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()
