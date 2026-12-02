
import math

import numpy as np

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.models.predictor import SignPredictor


router = APIRouter()

predictor = None


class RecognitionRequest(BaseModel):
    sequence: list[list[float]]


def get_predictor():
    global predictor

    if predictor is None:
        predictor = SignPredictor()

    return predictor


@router.post("/api/recognition/predict")
async def predict_sign(request: RecognitionRequest):

    sequence = request.sequence

    # Check sequence length
    if not 10 <= len(sequence) <= 100:
        raise HTTPException(
            status_code=400,
            detail="Sequence must contain between 10 and 100 frames."
        )

    # Check each frame has exactly 276 features
    if any(len(frame) != 276 for frame in sequence):
        raise HTTPException(
            status_code=400,
            detail="Each frame must contain exactly 276 features."
        )

    # Reject NaN and infinite values
    if not all(
        math.isfinite(value)
        for frame in sequence
        for value in frame
    ):
        raise HTTPException(
            status_code=400,
            detail="Sequence contains invalid numerical values."
        )

    try:
        model = get_predictor()

        result = await run_in_threadpool(
            model.predict,
            np.asarray(sequence, dtype=np.float32)
        )

        return {
            "status": "success",
            "frames": len(sequence),
            "prediction": result
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
