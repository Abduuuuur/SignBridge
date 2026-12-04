import { useEffect, useState } from "react";
import AnnotationViewer from "./AnnotationViewer";

interface VocabularySign {
    label: string;
    meaning: string;
    reference_url: string;
    status: string;
}

interface Annotation {
    label: string;
    start_frame: number;
    end_frame: number;
}

interface ContinuousFrame {
    timestamp: number;
    hands: {
        handedness: string;
        landmarks: { x: number; y: number; z: number }[];
        features: number[];
    }[];
}

interface ContinuousSequence {
    sequence_id: string;
    signer_id: string;
    session_id: string;
    frame_count: number;
    created_at: string;
    annotations: Annotation[];
    frames: ContinuousFrame[];
}

function ContinuousAnnotation() {
    const [sequences, setSequences] = useState<ContinuousSequence[]>([]);
    const [vocabulary, setVocabulary] = useState<VocabularySign[]>([]);
    const [selectedSequence, setSelectedSequence] = useState("");
    const [annotations, setAnnotations] = useState<Annotation[]>([]);
    const [startFrame, setStartFrame] = useState(0);
    const [endFrame, setEndFrame] = useState(0);
    const [selectedLabel, setSelectedLabel] = useState("");
    const [message, setMessage] = useState("");
    const [loading, setLoading] = useState(false);
    const [frames, setFrames] = useState<ContinuousFrame[]>([]);
    const [currentFrame, setCurrentFrame] = useState(0);
    const [isPlaying, setIsPlaying] = useState(false);

    useEffect(() => {
        loadSequences();
        loadVocabulary();
    }, []);
    useEffect(() => {
    if (!isPlaying || frames.length === 0) return;

    const interval = setInterval(() => {
        setCurrentFrame(previous => {
            if (previous >= frames.length - 1) {
                setIsPlaying(false);
                return 0;
            }

            return previous + 1;
        });
    }, 100);

    return () => clearInterval(interval);
}, [isPlaying, frames]);

    const loadSequences = async () => {
        try {
            const response = await fetch(
                "http://127.0.0.1:8000/api/dataset/continuous-sequences"
            );

            if (!response.ok) {
                throw new Error("Could not load recordings.");
            }

            const data = await response.json();
            setSequences(data.sequences);
        } catch (error) {
            setMessage(
                error instanceof Error ? error.message : "Loading failed."
            );
        }
    };

    const loadVocabulary = async () => {
        try {
            const response = await fetch(
                "http://127.0.0.1:8000/api/dataset/vocabulary"
            );

            if (!response.ok) {
                throw new Error("Could not load vocabulary.");
            }

            const data = await response.json();
            setVocabulary(data.signs);
        } catch (error) {
            console.error("Vocabulary loading error:", error);
        }
    };

    const loadSequence = async (sequenceId: string) => {
        if (!sequenceId) return;

        setLoading(true);
        setMessage("");

        try {
            const response = await fetch(
                `http://127.0.0.1:8000/api/dataset/continuous-sequences/${sequenceId}`
            );

            if (!response.ok) {
                throw new Error("Could not load selected recording.");
            }

            const data = await response.json();

            setSelectedSequence(sequenceId);
            setIsPlaying(false);
            setAnnotations(data.annotations || []);
            setFrames(data.frames || []);
            setCurrentFrame(0);
            setStartFrame(0);
            setEndFrame(0);
            setSelectedLabel("");
        } catch (error) {
            setMessage(
                error instanceof Error ? error.message : "Loading failed."
            );
        } finally {
            setLoading(false);
        }
    };

    const addAnnotation = () => {
        if (!selectedLabel) {
            setMessage("Select a sign first.");
            return;
        }

        if (endFrame <= startFrame) {
            setMessage("End frame must be after start frame.");
            return;
        }

        const newAnnotation: Annotation = {
            label: selectedLabel,
            start_frame: startFrame,
            end_frame: endFrame
        };

        setAnnotations(previous =>
            [...previous, newAnnotation].sort(
                (a, b) => a.start_frame - b.start_frame
            )
        );

        setMessage("Annotation added. Remember to save your changes.");
    };

    const removeAnnotation = (index: number) => {
        setAnnotations(previous =>
            previous.filter((_, i) => i !== index)
        );
    };

    const saveAnnotations = async () => {
        if (!selectedSequence) return;

        try {
            const response = await fetch(
                `http://127.0.0.1:8000/api/dataset/continuous-sequences/${selectedSequence}/annotations`,
                {
                    method: "PUT",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ annotations })
                }
            );

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.detail || "Saving failed.");
            }

            setMessage("Annotations saved successfully!");
            await loadSequences();
        } catch (error) {
            setMessage(
                error instanceof Error ? error.message : "Saving failed."
            );
        }
    };

    const currentSequence = sequences.find(
        sequence => sequence.sequence_id === selectedSequence
    );

    return (
        <section className="recognition-section">
            <h2>Continuous Sequence Annotation</h2>

            <p>
                Select a recording, identify sign boundaries,
                and assign vocabulary labels.
            </p>

            <label>Select recording:</label>

            <select
                value={selectedSequence}
                onChange={event => loadSequence(event.target.value)}
            >
                <option value="">Choose a recording</option>

                {sequences.map(sequence => (
                    <option
                        key={sequence.sequence_id}
                        value={sequence.sequence_id}
                    >
                        {sequence.sequence_id} ({sequence.frame_count} frames)
                    </option>
                ))}
            </select>

            {loading && <p>Loading recording...</p>}

            {currentSequence && (
                <>
                    <p>
                        Total frames: {currentSequence.frame_count}
                    </p>
                    <div className="frame-player">
    <h3>Recording Player</h3>

    <p>
        Frame: {currentFrame + 1} / {frames.length}
    </p>

    <input
        type="range"
        min="0"
        max={Math.max(frames.length - 1, 0)}
        value={currentFrame}
        onChange={event => setCurrentFrame(Number(event.target.value))}
        disabled={frames.length === 0}
    />
    

    <div>
        <button
    onClick={() => setIsPlaying(previous => !previous)}
    disabled={frames.length === 0}
>
    {isPlaying ? "Pause" : "Play"}
</button>
        <button
            onClick={() => setCurrentFrame(0)}
            disabled={frames.length === 0}
        >
            First Frame
        </button>

        <button
            onClick={() => setCurrentFrame(previous =>
                Math.max(0, previous - 1)
            )}
            disabled={currentFrame === 0}
        >
            Previous
        </button>

        <button
            onClick={() => setCurrentFrame(previous =>
                Math.min(frames.length - 1, previous + 1)
            )}
            disabled={currentFrame >= frames.length - 1}
        >
            Next
        </button>

        <button
            onClick={() => setCurrentFrame(frames.length - 1)}
            disabled={frames.length === 0}
        >
            Last Frame
        </button>
    </div>
    <div>
    <button
        onClick={() => {
            setIsPlaying(false);
            setStartFrame(currentFrame);
        }}
    >
        Set Start Frame ({currentFrame})
    </button>

    <button
        onClick={() => {
            setIsPlaying(false);
            setEndFrame(currentFrame);
        }}
    >
        Set End Frame ({currentFrame})
    </button>
</div>

    {frames[currentFrame] && (
        <p>
            Timestamp: {frames[currentFrame].timestamp.toFixed(0)} ms
            <br />
            Detected hands: {frames[currentFrame].hands.length}
        </p>
    )}
    {frames[currentFrame] && (
    frames[currentFrame].hands.length > 0 ? (
        <AnnotationViewer
            landmarks={frames[currentFrame].hands.map(
                hand => hand.landmarks
            )}
        />
    ) : (
        <p>No hands detected in this frame.</p>
    )
)}
</div>

                    <h3>Add sign annotation</h3>

                    <label>Sign:</label>

                    <select
                        value={selectedLabel}
                        onChange={event => setSelectedLabel(event.target.value)}
                    >
                        <option value="">Choose a sign</option>

                        {vocabulary.map(sign => (
                            <option key={sign.label} value={sign.label}>
                                {sign.label} — {sign.meaning}
                            </option>
                        ))}
                    </select>

                    <label>Start frame:</label>

                    <input
                        type="number"
                        min="0"
                        max={currentSequence.frame_count - 1}
                        value={startFrame}
                        onChange={event => setStartFrame(Number(event.target.value))}
                    />

                    <label>End frame:</label>

                    <input
                        type="number"
                        min="0"
                        max={currentSequence.frame_count - 1}
                        value={endFrame}
                        onChange={event => setEndFrame(Number(event.target.value))}
                    />

                    <button onClick={addAnnotation}>
                        Add Annotation
                    </button>

                    <h3>Annotations</h3>

                    {annotations.length === 0 ? (
                        <p>No annotations yet.</p>
                    ) : (
                        <ol>
                            {annotations.map((annotation, index) => (
                                <li key={index}>
                                    {annotation.label}: frames{" "}
                                    {annotation.start_frame}–{annotation.end_frame}

                                    <button
                                        onClick={() => removeAnnotation(index)}
                                    >
                                        Remove
                                    </button>
                                </li>
                            ))}
                        </ol>
                    )}

                    <button onClick={saveAnnotations}>
                        Save Annotations
                    </button>
                </>
            )}

            {message && <p>{message}</p>}
        </section>
    );
}

export default ContinuousAnnotation;
