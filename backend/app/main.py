from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.websocket import router as websocket_router
from app.api.dataset import router as dataset_router
from app.api.recognition import router as recognition_router

app = FastAPI(
    title="SignBridge API",
    description="LSF Continuous Sign Recognition",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(websocket_router)
app.include_router(dataset_router)
app.include_router(recognition_router)

@app.get("/")
def home():
    return {
        "message": "Welcome to SignBridge!",
        "project": "AI Sign Language Recognition"
    }


@app.get("/health")
def health():
    return {
        "status": "online",
        "backend": "FastAPI",
        "project": "SignBridge"
    }


@app.get("/api/info")
def project_info():
    return {
        "name": "SignBridge",
        "language": "LSF",
        "recognition": "Continuous Sign Recognition",
        "ai_models": ["Random Forest", "BiLSTM"]
    }