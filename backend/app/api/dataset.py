
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.dataset_service import DatasetService
import json
from pathlib import Path

router = APIRouter()
dataset_service = DatasetService()


class SequenceRequest(BaseModel):
    label: str
    signer_id: str
    session_id: str
    frames: list[dict]
class ContinuousSequenceRequest(BaseModel):
    signer_id: str
    session_id: str
    frames: list[dict]


@router.post("/api/dataset/sequences")
async def save_sequence(request: SequenceRequest):
    try:
        sequence_id = dataset_service.save_sequence(
            label=request.label,
            signer_id=request.signer_id,
            session_id=request.session_id,
            frames=request.frames
        )

        return {
            "status": "success",
            "sequence_id": sequence_id,
            "message": "Sequence saved successfully"
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
@router.get("/api/dataset/vocabulary")
async def get_vocabulary():
    project_root = Path(__file__).resolve().parents[3]
    vocabulary_file = (
        project_root / "data" / "annotations" / "vocabulary.json"
    )

    if not vocabulary_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Vocabulary file not found."
        )

    try:
        with open(vocabulary_file, "r", encoding="utf-8") as file:
            vocabulary = json.load(file)

        return vocabulary

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Invalid vocabulary JSON file."
        )

@router.get("/api/dataset/summary")
async def get_dataset_summary():
    project_root = Path(__file__).resolve().parents[3]

    vocabulary_file = (
        project_root / "data" / "annotations" / "vocabulary.json"
    )
    sequences_file = (
        project_root / "data" / "processed" / "sequences.jsonl"
    )

    if not vocabulary_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Vocabulary file not found."
        )

    try:
        with open(vocabulary_file, "r", encoding="utf-8") as file:
            vocabulary = json.load(file)

        sequences = []

        if sequences_file.exists():
            with open(sequences_file, "r", encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        sequences.append(json.loads(line))

        signs_summary = []
        vocabulary_labels = {
            sign["label"] for sign in vocabulary["signs"]
        }

        for sign in vocabulary["signs"]:
            label = sign["label"]

            recordings = [
                sequence for sequence in sequences
                if sequence.get("label") == label
            ]

            detection_rates = []

            for recording in recordings:
                frames = recording.get("frames", [])

                if frames:
                    detected_frames = sum(
                        1 for frame in frames
                        if frame.get("hands")
                    )

                    rate = detected_frames / len(frames) * 100
                    detection_rates.append(rate)

            average_rate = (
                sum(detection_rates) / len(detection_rates)
                if detection_rates else 0
            )

            target = 10
            count = len(recordings)

            signs_summary.append({
                "label": label,
                "meaning": sign["meaning"],
                "count": count,
                "target": target,
                "progress_percent": min(count / target * 100, 100),
                "average_detection_rate": round(average_rate, 1)
            })

        vocabulary_recordings = sum(
            sign["count"] for sign in signs_summary
        )

        unclassified_recordings = sum(
            1 for sequence in sequences
            if sequence.get("label") not in vocabulary_labels
        )

        return {
            "total_records": len(sequences),
            "vocabulary_recordings": vocabulary_recordings,
            "unclassified_recordings": unclassified_recordings,
            "signs": signs_summary
        }

    except (json.JSONDecodeError, KeyError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read dataset: {str(error)}"
        )

@router.post("/api/dataset/continuous-sequences")
async def save_continuous_sequence(request: ContinuousSequenceRequest):
    try:
        sequence_id = dataset_service.save_continuous_sequence(
            signer_id=request.signer_id,
            session_id=request.session_id,
            frames=request.frames
        )

        return {
            "status": "success",
            "sequence_id": sequence_id,
            "message": "Continuous sequence saved successfully"
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) 
@router.get("/api/dataset/continuous-sequences")
async def get_continuous_sequences():
    try:
        sequences = dataset_service.get_continuous_sequences()

        return {
            "total": len(sequences),
            "sequences": [
                {
                    "sequence_id": sequence["sequence_id"],
                    "signer_id": sequence["signer_id"],
                    "session_id": sequence["session_id"],
                    "frame_count": sequence["frame_count"],
                    "created_at": sequence["created_at"],
                    "annotations": sequence.get("annotations", [])
                }
                for sequence in sequences
            ]
        }

    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=500, detail=str(error))


class AnnotationRequest(BaseModel):
    annotations: list[dict]


@router.put("/api/dataset/continuous-sequences/{sequence_id}/annotations")
async def update_continuous_annotations(
    sequence_id: str,
    request: AnnotationRequest
):
    try:
        dataset_service.update_continuous_annotations(
            sequence_id=sequence_id,
            annotations=request.annotations
        )

        return {
            "status": "success",
            "sequence_id": sequence_id,
            "message": "Annotations saved successfully"
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
@router.get("/api/dataset/continuous-sequences/{sequence_id}")
async def get_continuous_sequence(sequence_id: str):
    sequences = dataset_service.get_continuous_sequences()

    for sequence in sequences:
        if sequence["sequence_id"] == sequence_id:
            return sequence

    raise HTTPException(
        status_code=404,
        detail="Continuous sequence not found."
    )