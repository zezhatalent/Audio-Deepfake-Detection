from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import numpy as np
import os
import sys

# Ensure project root is on sys.path so "app.*" imports work regardless of cwd.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from app.classifier import AudioDeepfakeClassifier
from app.synthetic_data import AudioDeepfakeDataset
from app.realtime_pipeline import RealTimePipeline

app = FastAPI(
    title="Audio Deepfake Detection API",
    description="Detect voice cloning and deepfake audio",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global classifier instance
classifier = None
realtime_pipeline = None


class AudioData(BaseModel):
    spectrogram: List[List[float]]
    sample_rate: int = 16000


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    class_id: int
    probabilities: List[float]


class RiskScoreResponse(BaseModel):
    risk_score: float
    status: str
    confidence: float
    recent_predictions: int


@app.on_event("startup")
async def startup_event():
    global classifier, realtime_pipeline
    print("Loading classifier...")

    # Try to load a pretrained checkpoint; fall back to random weights.
    checkpoint_path = os.path.join(_PROJECT_ROOT, "models", "classifier.pth")
    classifier = AudioDeepfakeClassifier(model_type="resnet1d")
    if os.path.exists(checkpoint_path):
        try:
            classifier.load_model(checkpoint_path)
            print("Loaded pretrained checkpoint.")
        except Exception as exc:
            print(f"Warning: could not load checkpoint ({exc}); using random weights.")
    else:
        print("No checkpoint found; using untrained model.")

    print("Classifier ready!")

    # Initialize realtime pipeline
    realtime_pipeline = RealTimePipeline(classifier)


@app.get("/")
async def root():
    return {
        "service": "Audio Deepfake Detection",
        "version": "1.0.0",
        "endpoints": [
            "/api/health",
            "/api/predict",
            "/api/realtime/add_audio",
            "/api/realtime/risk_score",
            "/api/realtime/history"
        ]
    }


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "classifier_loaded": classifier is not None,
        "model_type": "resnet1d"
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(audio: AudioData):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Classifier not loaded")

    try:
        spectrogram = np.array(audio.spectrogram, dtype=np.float32)
        result = classifier.predict(spectrogram)
        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
            class_id=result["class"],
            probabilities=result["probabilities"],
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict_synthetic")
async def predict_synthetic(label: Optional[str] = "random"):
    """Predict on synthetic data for testing"""
    if classifier is None:
        raise HTTPException(status_code=503, detail="Classifier not loaded")

    dataset = AudioDeepfakeDataset(num_samples=10)

    if label == "genuine":
        sample = next(s for s in dataset.samples if s["label"] == 0)
    elif label == "fake":
        sample = next(s for s in dataset.samples if s["label"] == 1)
    else:
        sample = dataset.samples[np.random.randint(len(dataset.samples))]

    result = classifier.predict(sample["spectrogram"])
    result["true_label"] = sample["label"]
    result["true_type"] = sample["sample_type"]

    return result


@app.post("/api/realtime/add_audio")
async def add_audio(audio_data: List[float]):
    """Add audio chunk to realtime pipeline"""
    if realtime_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    realtime_pipeline.add_audio(np.array(audio_data, dtype=np.float32))
    return {"status": "ok", "buffer_size": len(realtime_pipeline.buffer)}


@app.get("/api/realtime/risk_score", response_model=RiskScoreResponse)
async def get_risk_score():
    """Get current risk score from realtime pipeline"""
    if realtime_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    risk_score, status, confidence = realtime_pipeline.get_risk_score()
    history_len = len(realtime_pipeline.predictions)

    return RiskScoreResponse(
        risk_score=risk_score,
        status=status,
        confidence=confidence,
        recent_predictions=history_len
    )


@app.get("/api/realtime/history")
async def get_history():
    """Get prediction history from realtime pipeline"""
    if realtime_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    history = realtime_pipeline.get_prediction_history()
    return {
        "predictions": history,
        "count": len(history)
    }


@app.post("/api/realtime/reset")
async def reset_pipeline():
    """Reset the realtime pipeline"""
    if realtime_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    realtime_pipeline.buffer.clear()
    realtime_pipeline.predictions.clear()
    return {"status": "ok", "message": "Pipeline reset"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)