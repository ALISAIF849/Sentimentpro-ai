from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
BASE_MODEL_NAME = "distilbert-base-uncased"
LABEL_MAP = {0: "negative", 1: "positive"}


class PredictRequest(BaseModel):
    review: str = Field(..., min_length=3, description="Customer review text")


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float
    model_path: str


def _get_latest_checkpoint(models_dir: Path) -> Optional[Path]:
    checkpoints = [p for p in models_dir.glob("checkpoint-*") if p.is_dir()]
    if not checkpoints:
        return None

    def checkpoint_step(path: Path) -> int:
        suffix = path.name.replace("checkpoint-", "")
        return int(suffix) if suffix.isdigit() else -1

    return sorted(checkpoints, key=checkpoint_step)[-1]


def _resolve_model_path() -> Path:
    latest_checkpoint = _get_latest_checkpoint(MODELS_DIR)
    if latest_checkpoint is not None:
        return latest_checkpoint

    if (MODELS_DIR / "config.json").exists():
        return MODELS_DIR

    raise FileNotFoundError(
        "No trained model found in models/. Run python src/train.py first."
    )


app = FastAPI(title="SentimentPro API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_PATH = _resolve_model_path()
TOKENIZER = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
MODEL = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
MODEL.eval()


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model_path": str(MODEL_PATH)}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    text = payload.review.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    inputs = TOKENIZER(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.no_grad():
        outputs = MODEL(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)
        predicted_id = int(torch.argmax(probabilities, dim=1).item())
        confidence = float(probabilities[0][predicted_id].item())

    return PredictResponse(
        sentiment=LABEL_MAP.get(predicted_id, "unknown"),
        confidence=confidence,
        model_path=str(MODEL_PATH.relative_to(ROOT_DIR)),
    )
