
import cv2
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from app.vision.hand_detector import HandDetector
from app.vision.feature_extractor import HandFeatureExtractor   


router = APIRouter()


@router.websocket("/ws/hand-detection")
async def hand_detection(websocket: WebSocket):
    await websocket.accept()

    detector = None
    frame_count = 0

    try:
        # Create one detector for this WebSocket connection
        detector = HandDetector(max_hands=2)
        extractor = HandFeatureExtractor()

        await websocket.send_json({
            "type": "connection",
            "status": "connected",
            "message": "MediaPipe hand detection ready"
        })

        while True:
            # Receive a binary JPEG frame from React
            image_bytes = await websocket.receive_bytes()

            # Decode JPEG into an OpenCV image (BGR)
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if frame is None:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid image frame"
                })
                continue

            # Convert BGR to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # MediaPipe VIDEO mode requires increasing timestamps
            timestamp_ms = frame_count * 33
            frame_count += 1

            # Run CPU-bound detection without blocking the event loop
            hands = await run_in_threadpool(
                detector.detect,
                frame_rgb,
                timestamp_ms
            )

            # Send detection results back to React
            results = []

            for hand in hands:
                features = extractor.extract(hand["landmarks"])

                results.append({
                    "handedness": hand["handedness"],
                    "landmarks": hand["landmarks"],
                    "features": features["feature_vector"],
                    "distances": features["distances"],
                    "angles": features["angles"]
                })

            # Return landmarks and features to React
            await websocket.send_json({
                "type": "detection",
                "hands_detected": len(results),
                "hands": results
            })

    except WebSocketDisconnect:
        print("React client disconnected")

    except Exception as error:
        print(f"WebSocket error: {error}")

        try:
            await websocket.send_json({
                "type": "error",
                "message": str(error)
            })
        except Exception:
            pass

    finally:
        if detector is not None:
            detector.close()
