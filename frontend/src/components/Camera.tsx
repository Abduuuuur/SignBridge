
import { useEffect, useRef, useState } from "react";
import HandOverlay from "./HandOverlay";
import { buildFrameFeatures } from "../services/featureBuilder";
import { MovementDetector } from "../services/movementDetector";

interface VocabularySign {
    label: string;
    meaning: string;
    reference_url: string;
    status: string;
}

interface VocabularyResponse {
    dataset_name: string;
    language: string;
    signer_id: string;
    signs: VocabularySign[];
}

interface Landmark {
  x: number;
  y: number;
  z: number;
}

interface DetectedHand {
  handedness: string;
  landmarks: Landmark[];
  features: number[];
  distances: number[];
  angles: number[];
}


const VIDEO_WIDTH = 640;
const VIDEO_HEIGHT = 480;
const CONFIDENCE_THRESHOLD = 50;

function Camera() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const movementDetectorRef = useRef(new MovementDetector());
  const continuousFramesRef = useRef<number[][]>([]);
  const continuousWindowRef = useRef<number[][]>([]);
  const continuousFrameCounterRef = useRef(0);
  const continuousPredictionInProgressRef = useRef(false);
const continuousLastPredictionFrameRef = useRef(0);
  const [continuousMode, setContinuousMode] = useState(false);
  const [continuousPredictions, setContinuousPredictions] = useState<string[]>([]);
  const continuousModeRef = useRef(false);

  const [cameraStatus, setCameraStatus] = useState("Starting camera...");
  const [backendStatus, setBackendStatus] = useState("Connecting...");
  const [error, setError] = useState<string | null>(null);
  const [hands, setHands] = useState<DetectedHand[]>([]);
  const [recording, setRecording] = useState(false);
  const [remainingSeconds, setRemainingSeconds] = useState(6);
  const [frameCount, setFrameCount] = useState(0);
  const [recordingStats, setRecordingStats] = useState<{
    totalFrames: number;
    duration: number;
    detectedFrames: number;
    emptyFrames: number;
    totalHandDetections: number;
    detectionRate: number;
} | null>(null);
const [label, setLabel] = useState("");
const [vocabulary, setVocabulary] = useState<VocabularySign[]>([]);
const [vocabularyError, setVocabularyError] = useState("");
const [signerId, setSignerId] = useState("person_01");
const [sessionId, setSessionId] = useState("session_02");
const [recordingMessage, setRecordingMessage] = useState("");

const framesRef = useRef<any[]>([]);
// Live AI recognition
const [recognitionRecording, setRecognitionRecording] = useState(false);
const [recognitionRemaining, setRecognitionRemaining] = useState(6);
const [recognitionMessage, setRecognitionMessage] = useState("");
const [recognitionResult, setRecognitionResult] = useState<any>(null);

const recognitionFramesRef = useRef<number[][]>([]);
const recognitionRef = useRef(false);

const recognitionTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
const recognitionIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
const recordingRef = useRef(false);
const recordingTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
const countdownIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
const recordingStartRef = useRef(0);
// Continuous dataset recording
const [continuousRecording, setContinuousRecording] = useState(false);
const [continuousRecordingMessage, setContinuousRecordingMessage] = useState("");
const [continuousRecordingSeconds, setContinuousRecordingSeconds] = useState(0);
const [continuousDatasetFrameCount, setContinuousDatasetFrameCount] = useState(0);

const continuousRecordingRef = useRef(false);
const continuousDatasetFramesRef = useRef<any[]>([]);
const continuousRecordingStartRef = useRef(0);
const continuousRecordingIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

const startContinuousRecording = () => {
    if (continuousRecordingRef.current || recordingRef.current || recognitionRef.current) {
        setContinuousRecordingMessage(
            "Stop other recording modes before starting a continuous recording."
        );
        return;
    }

    continuousDatasetFramesRef.current = [];
    setContinuousDatasetFrameCount(0);
    continuousRecordingStartRef.current = Date.now();

    continuousRecordingRef.current = true;
    setContinuousRecording(true);
    setContinuousRecordingSeconds(0);
    setContinuousRecordingMessage("Recording continuous sequence...");

    continuousRecordingIntervalRef.current = setInterval(() => {
        const elapsed = Math.floor(
            (Date.now() - continuousRecordingStartRef.current) / 1000
        );

        setContinuousRecordingSeconds(elapsed);
    }, 1000);
};

const stopContinuousRecording = async () => {
    if (!continuousRecordingRef.current) return;

    continuousRecordingRef.current = false;
    setContinuousRecording(false);

    if (continuousRecordingIntervalRef.current) {
        clearInterval(continuousRecordingIntervalRef.current);
        continuousRecordingIntervalRef.current = null;
    }

    const frames = [...continuousDatasetFramesRef.current];
    continuousDatasetFramesRef.current = [];
    setContinuousDatasetFrameCount(0);

    if (frames.length < 10) {
        setContinuousRecordingMessage(
            `Recording too short: ${frames.length} frames. Minimum is 10.`
        );
        return;
    }

    setContinuousRecordingMessage("Saving continuous recording...");

    try {
        const response = await fetch(
            "http://127.0.0.1:8000/api/dataset/continuous-sequences",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    signer_id: signerId,
                    session_id: sessionId,
                    frames
                })
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Failed to save recording.");
        }

        setContinuousRecordingMessage(
            `Saved successfully! ID: ${result.sequence_id} (${frames.length} frames)`
        );

    } catch (error) {
        console.error("Continuous dataset error:", error);

        setContinuousRecordingMessage(
            error instanceof Error ? error.message : "Failed to save recording."
        );
    }
};

const startRecognition = () => {

    if (recording || recognitionRef.current) {
        return;
    }

    recognitionFramesRef.current = [];

    setRecognitionResult(null);
    setRecognitionMessage("Collecting frames...");
    setRecognitionRemaining(6);

    recognitionRef.current = true;
    setRecognitionRecording(true);

    recognitionIntervalRef.current = setInterval(() => {
        setRecognitionRemaining((seconds) =>
            Math.max(seconds - 1, 0)
        );
    }, 1000);

    recognitionTimeoutRef.current = setTimeout(() => {
        void stopRecognition();
    }, 6000);
};


const stopRecognition = async () => {

    recognitionRef.current = false;
    setRecognitionRecording(false);

    if (recognitionTimeoutRef.current !== null) {
        clearTimeout(recognitionTimeoutRef.current);
        recognitionTimeoutRef.current = null;
    }

    if (recognitionIntervalRef.current !== null) {
        clearInterval(recognitionIntervalRef.current);
        recognitionIntervalRef.current = null;
    }

    setRecognitionRemaining(0);

    const sequence = recognitionFramesRef.current;

    if (sequence.length < 10) {
        setRecognitionMessage(
            `Not enough frames collected: ${sequence.length}. Try again.`
        );
        return;
    }

    setRecognitionMessage("Analyzing with BiLSTM...");

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/api/recognition/predict",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    sequence
                })
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(
                result.detail || "Recognition failed."
            );
        }

        const prediction = result.prediction;

if (prediction.confidence < CONFIDENCE_THRESHOLD) {
    setRecognitionResult({
        ...prediction,
        label: "UNCERTAIN"
    });

    setRecognitionMessage(
        "The model is not confident enough. Please repeat the sign."
    );
} else {
    setRecognitionResult(prediction);
    setRecognitionMessage("Recognition complete!");
}

    } catch (error) {

        setRecognitionMessage(
            error instanceof Error
                ? error.message
                : "An error occurred."
        );
    }
};


const startContinuousRecognition = () => {
    if (recording || recognitionRef.current || continuousModeRef.current) {
        return;
    }

    continuousFramesRef.current = [];
    movementDetectorRef.current.reset();

    setContinuousPredictions([]);
    setRecognitionResult(null);
    setRecognitionMessage("Listening for signs...");

    continuousModeRef.current = true;
    setContinuousMode(true);
};

const stopContinuousRecognition = () => {
    continuousModeRef.current = false;
    setContinuousMode(false);

    movementDetectorRef.current.reset();
    continuousFramesRef.current = [];

    setRecognitionMessage("Continuous recognition stopped.");
};



const predictContinuousSegment = async (
    sequence: number[][]
): Promise<{ label: string; confidence: number } | null> => {

    if (sequence.length < 10) {
        return null;
    }

    const startTime = performance.now();

    try {
        const response = await fetch(
            "http://127.0.0.1:8000/api/recognition/predict",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ sequence })
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Recognition failed.");
        }

        console.log(
            "Prediction response time:",
            (performance.now() - startTime).toFixed(0),
            "ms"
        );

        const prediction = result.prediction;

        const label =
            prediction.confidence >= CONFIDENCE_THRESHOLD
                ? prediction.label
                : "UNCERTAIN";

        return {
            label,
            confidence: prediction.confidence
        };

    } catch (error) {
        console.error("Continuous recognition error:", error);
        return null;
    }
};


const startRecording = () => {
    if (!label.trim()) {
        setRecordingMessage("Please select a sign label.");
        return;
    }

    framesRef.current = [];
    recordingStartRef.current = Date.now();

    setRemainingSeconds(6);

    recordingRef.current = true;
    setRecording(true);
    setRecordingMessage("Recording...");

    countdownIntervalRef.current = setInterval(() => {
        setRemainingSeconds((seconds) => Math.max(seconds - 1, 0));
    }, 1000);

    recordingTimeoutRef.current = setTimeout(() => {
        if (recordingRef.current) {
            setRecordingMessage("Time limit reached. Saving...");
            void stopRecording();
        }
    }, 6000);
};


const stopRecording = async () => {
    recordingRef.current = false;
    setRecording(false);

    if (recordingTimeoutRef.current !== null) {
        clearTimeout(recordingTimeoutRef.current);
        recordingTimeoutRef.current = null;
    }

    if (countdownIntervalRef.current !== null) {
        clearInterval(countdownIntervalRef.current);
        countdownIntervalRef.current = null;
    }

    setRemainingSeconds(0);

    const frames = framesRef.current;
    const detectedFrames = frames.filter(
    (frame) => frame.hands.length > 0
).length;

const emptyFrames = frames.length - detectedFrames;

const totalHandDetections = frames.reduce(
    (total, frame) => total + frame.hands.length,
    0
);

const duration =
    frames.length > 0
        ? frames[frames.length - 1].timestamp / 1000
        : 0;

const detectionRate =
    frames.length > 0
        ? (detectedFrames / frames.length) * 100
        : 0;

setRecordingStats({
    totalFrames: frames.length,
    duration,
    detectedFrames,
    emptyFrames,
    totalHandDetections,
    detectionRate
});

    if (frames.length === 0) {
        setRecordingMessage("No frames captured.");
        return;
    }

    try {
        const response = await fetch(
            "http://127.0.0.1:8000/api/dataset/sequences",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    label,
                    signer_id: signerId,
                    session_id: sessionId,
                    frames
                })
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Saving failed.");
        }

        setRecordingMessage(
            `Saved successfully! ID: ${result.sequence_id}`
        );

    } catch (error) {
        setRecordingMessage(
            error instanceof Error ? error.message : "An error occurred."
        );
    }
};
useEffect(() => {
    const loadVocabulary = async () => {
        try {
            const response = await fetch(
                "http://127.0.0.1:8000/api/dataset/vocabulary"
            );

            if (!response.ok) {
                throw new Error("Unable to load vocabulary.");
            }

            const data: VocabularyResponse = await response.json();

            setVocabulary(data.signs);

            if (data.signs.length > 0) {
                setLabel(data.signs[0].label);
            }

        } catch (error) {
            console.error("Vocabulary loading error:", error);
            setVocabularyError("Could not load the LSF vocabulary.");
        }
    };

    loadVocabulary();
}, []);
  useEffect(() => {
    let stream: MediaStream | null = null;
    let socket: WebSocket | null = null;
    let animationId = 0;
    let cancelled = false;
    let lastSent = 0;
    let encoding = false;
    let waitingForResult = false;

    async function start() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: VIDEO_WIDTH },
            height: { ideal: VIDEO_HEIGHT }
          },
          audio: false
        });

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setCameraStatus("Camera connected");
        }

        socket = new WebSocket(
          "ws://127.0.0.1:8000/ws/hand-detection"
        );

        socket.binaryType = "blob";

        socket.onopen = () => {
          setBackendStatus("Connected");
        };

        socket.onmessage = (event: MessageEvent) => {
          const data = JSON.parse(event.data);

          if (data.type === "connection") {
            console.log(data.message);
          }

          
if (data.type === "detection") {

    // Allow the next frame to be sent
    waitingForResult = false;

    setHands(data.hands);
    // Collect frames for continuous dataset recording
if (continuousRecordingRef.current) {
    const frame = {
        timestamp: Date.now() - continuousRecordingStartRef.current,
        hands: data.hands.map((hand: DetectedHand) => ({
            handedness: hand.handedness,
            landmarks: hand.landmarks,
            features: hand.features
        }))
    };

    continuousDatasetFramesRef.current.push(frame);
    setContinuousDatasetFrameCount(
    continuousDatasetFramesRef.current.length
);
}
        // Collect temporal features for BiLSTM recognition
    if (recognitionRef.current) {

        const frameFeatures = buildFrameFeatures(data.hands);

        recognitionFramesRef.current.push(frameFeatures);
    }

if (continuousModeRef.current) {
    const currentFrameFeatures = buildFrameFeatures(data.hands);

continuousWindowRef.current.push(currentFrameFeatures);

if (continuousWindowRef.current.length > 57) {
    continuousWindowRef.current.shift();
}

continuousFrameCounterRef.current++;
    const movementState = movementDetectorRef.current.update(
        data.hands
    );

    if (movementState === "started") {
        // Start collecting a new sign
        continuousFramesRef.current = [];

        continuousFramesRef.current.push(
            buildFrameFeatures(data.hands)
        );

        console.log("Sign movement started");
    }

    else if (movementState === "recording") {
        // Continue collecting the current sign
        continuousFramesRef.current.push(
            buildFrameFeatures(data.hands)
        );
    }

    else if (movementState === "ended") {
        // Movement stopped: classify the completed segment
        const completedSequence = [
            ...continuousFramesRef.current
        ];

        continuousFramesRef.current = [];

        console.log(
            "Sign movement ended. Frames:",
            completedSequence.length
        );

        void predictContinuousSegment(completedSequence);
    }
}


    if (recordingRef.current) {
        const frame = {
            timestamp: Date.now() - recordingStartRef.current,
            hands: data.hands.map((hand: DetectedHand) => ({
                handedness: hand.handedness,
                landmarks: hand.landmarks,
                features: hand.features
            }))
        };

        framesRef.current.push(frame);
        setFrameCount(framesRef.current.length);
    }
}


          if (data.type === "error") {
            console.error("Backend error:", data.message);
            waitingForResult = false;
          }
        };

        socket.onerror = () => {
          setBackendStatus("Connection error");
        };

        socket.onclose = () => {
          setBackendStatus("Disconnected");
        };

        const sendFrame = (time: number) => {
          animationId = requestAnimationFrame(sendFrame);

          if (
            socket?.readyState !== WebSocket.OPEN ||
            !videoRef.current ||
            !canvasRef.current ||
            videoRef.current.readyState < 2 ||
            time - lastSent < 100 ||
            encoding ||
            waitingForResult
          ) {
            return;
          }

          lastSent = time;
          encoding = true;

          const video = videoRef.current;
          const canvas = canvasRef.current;
          const context = canvas.getContext("2d");

          if (!context) {
            encoding = false;
            return;
          }

          canvas.width = VIDEO_WIDTH;
          canvas.height = VIDEO_HEIGHT;

          context.drawImage(
            video,
            0,
            0,
            VIDEO_WIDTH,
            VIDEO_HEIGHT
          );

          canvas.toBlob(
            (blob) => {
              encoding = false;

              if (
                blob &&
                socket?.readyState === WebSocket.OPEN
              ) {
                waitingForResult = true;
                socket.send(blob);
              }
            },
            "image/jpeg",
            0.75
          );
        };

        animationId = requestAnimationFrame(sendFrame);

      } catch (err) {
        const message =
          err instanceof Error
            ? err.message
            : "Unable to start camera.";

        setError(message);
        setCameraStatus("Camera unavailable");
      }
    }

    start();

    return () => {
      cancelled = true;
      cancelAnimationFrame(animationId);
      socket?.close();

      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  return (
    <main style={{
      maxWidth: "850px",
      margin: "30px auto",
      padding: "20px",
      fontFamily: "Arial"
    }}>
      <h2>SignBridge - Live Hand Detection</h2>

      <p>
        Camera: <strong>{cameraStatus}</strong>
      </p>

      <p>
        Backend: <strong>{backendStatus}</strong>
      </p>

      {error && (
        <p style={{ color: "red" }}>{error}</p>
      )}

      {/* Webcam and landmark overlay */}
      <div style={{
        position: "relative",
        width: "100%",
        aspectRatio: "4 / 3",
        background: "#111",
        borderRadius: "12px",
        overflow: "hidden"
      }}>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            display: "block",
            transform: "scaleX(-1)"
          }}
        />

        <HandOverlay
          hands={hands}
          width={VIDEO_WIDTH}
          height={VIDEO_HEIGHT}
        />
      </div>

      {/* Hidden canvas used to capture webcam frames */}
      <canvas
        ref={canvasRef}
        style={{ display: "none" }}
      />
      
        <div className="recognition-panel">

      <h3>AI Sign Recognition</h3>

      <p>
          Recognize an LSF sign using the trained BiLSTM model.
      </p>

      {!recognitionRecording ? (
          <button
              onClick={startRecognition}
              disabled={recording}
          >
              Start AI Recognition
          </button>
      ) : (
          <button onClick={stopRecognition}>
              Stop and Analyze
          </button>
      )}

      {recognitionRecording && (
          <p>
              Time remaining: {recognitionRemaining}s
          </p>
      )}

      <p>Status: {recognitionMessage || "Ready"}</p>

      <p>
          Frames collected: {recognitionFramesRef.current.length}
      </p>

      {recognitionResult && (
          <div>
              <h3>Predicted sign</h3>

              <h2>{recognitionResult.label}</h2>

              <p>
                  Confidence: {recognitionResult.confidence}%
              </p>
          </div>
      )}

  </div>

<div className="recognition-section">
    <h3>Continuous Sign Recognition</h3>

    <p>
        Perform multiple signs without recording each one manually.
    </p>

    {!continuousMode ? (
        <button
            onClick={startContinuousRecognition}
            disabled={recording || recognitionRecording}
        >
            Start Continuous Recognition
        </button>
    ) : (
        <button
            onClick={stopContinuousRecognition}
        >
            Stop Continuous Recognition
        </button>
    )}

    <p>
        Status: {continuousMode ? "Listening..." : "Inactive"}
    </p>

    <div>
        <h4>Recognized signs</h4>

        {continuousPredictions.length === 0 ? (
            <p>No signs recognized yet.</p>
        ) : (
            <ol>
                {continuousPredictions.map((prediction, index) => (
                    <li key={index}>{prediction}</li>
                ))}
            </ol>
        )}
    </div>
</div>
<div className="recognition-section">
    <h3>Continuous Dataset Recorder</h3>

    <p>
        Record multiple consecutive signs for training the future sequence model.
    </p>

    {!continuousRecording ? (
        <button
            onClick={startContinuousRecording}
            disabled={continuousMode || recording || recognitionRecording}
        >
            Start Continuous Recording
        </button>
    ) : (
        <button onClick={stopContinuousRecording}>
            Stop & Save Recording
        </button>
    )}

    <p>
        Status: {continuousRecording ? "Recording..." : "Inactive"}
    </p>

    <p>
        Duration: {continuousRecordingSeconds}s
    </p>

    <p>
        Frames collected: {continuousDatasetFrameCount}
    </p>

    {continuousRecordingMessage && (
        <p>{continuousRecordingMessage}</p>
    )}
</div>


      <div className="recording-panel">
    <h3>Dataset Recorder</h3>

    <div>
    <label htmlFor="sign-label">Select an LSF sign:</label>

    <select
        id="sign-label"
        value={label}
        onChange={(e) => setLabel(e.target.value)}
        disabled={recording || vocabulary.length === 0}
    >
        {vocabulary.map((sign) => (
            <option key={sign.label} value={sign.label}>
                {sign.label}
            </option>
        ))}
    </select>

    {vocabularyError && (
        <p style={{ color: "red" }}>{vocabularyError}</p>
    )}

    {vocabulary.length > 0 && (
        <p>
            Meaning: {
                vocabulary.find((sign) => sign.label === label)?.meaning
            }
        </p>
    )}
</div>

    <input
        type="text"
        placeholder="Signer ID"
        value={signerId}
        onChange={(e) => setSignerId(e.target.value)}
        disabled={recording}
    />

    <input
        type="text"
        placeholder="Session ID"
        value={sessionId}
        onChange={(e) => setSessionId(e.target.value)}
        disabled={recording}
    />

    {!recording && !recognitionRecording ? (
        <button onClick={startRecording}>
            Start Recording
        </button>
    ) : (
        <button onClick={stopRecording}>
            Stop Recording
        </button>
    )}
    {recording && (
    <p>
        Time remaining: <strong>{remainingSeconds}s</strong>
    </p>
)}

    <p>
        Status: {recording ? "Recording..." : "Not recording"}
    </p>

    <p>
        Frames collected: {frameCount}
    </p>

    <p>{recordingMessage}</p>
    {recordingStats && (
    <div className="recording-stats">
        <h3>Recording Statistics</h3>

        <p>Total frames: {recordingStats.totalFrames}</p>
        <p>Duration: {recordingStats.duration.toFixed(2)} seconds</p>
        <p>Frames with hands: {recordingStats.detectedFrames}</p>
        <p>Frames without hands: {recordingStats.emptyFrames}</p>
        <p>Total hand detections: {recordingStats.totalHandDetections}</p>
        <p>Detection rate: {recordingStats.detectionRate.toFixed(1)}%</p>
    </div>
)}
</div>

      {/* Detection information */}
      <section style={{
        marginTop: "20px",
        padding: "20px",
        background: "#f1f5f9",
        borderRadius: "12px",
        color: "#111"
      }}>
        <h3>Detection Results</h3>

        <p>
          Hands detected: <strong>{hands.length}</strong>
        </p>

        {hands.map((hand, index) => (
  <div key={index}>
    <h4>Hand {index + 1}: {hand.handedness}</h4>

    <p>Landmarks: {hand.landmarks.length}</p>

    <p>
      Features extracted: {hand.features.length}
    </p>

    <p>
  Distances: {hand.distances.map(value => value.toFixed(3)).join(", ")}
</p>

<p>
  Angles: {hand.angles.map(value => value.toFixed(3)).join(", ")}
</p>
  </div>
))}

        {hands.length === 0 && (
          <p>No hands detected. Show your hands to the camera.</p>
        )}
      </section>
    </main>
  );
}

export default Camera;
