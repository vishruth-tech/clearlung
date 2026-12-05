from contextlib import asynccontextmanager
import io

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from sqlalchemy.orm import Session

from app.db import Prediction, create_tables, get_db
from app.model import looks_like_xray, predict_image
from app.schemas import FeedbackRequest, PredictionResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()  # Ensure tables exist when the API boots up
    yield

app = FastAPI(title="ClearLung — Chest X-Ray Screening API", lifespan=lifespan)

@app.get("/", include_in_schema=False)
def home():
    return FileResponse("static/index.html")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    image_bytes = await file.read()

    try:
        image = Image.open(io.BytesIO(image_bytes))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a JPEG or PNG.",
        )

    if not looks_like_xray(image):
        raise HTTPException(
            status_code=422,
            detail="Image does not look like a chest X-ray.",
        )

    result = predict_image(image)

    row = Prediction(
        filename=file.filename or "unknown",
        label=result["label"],
        confidence=result["confidence"],
        p_pneumonia=result["p_pneumonia"],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row

@app.post("/feedback", response_model=PredictionResponse)
def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)):
    row = db.query(Prediction).filter(Prediction.id == payload.prediction_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction ID not found.")

    row.correct_label = payload.correct_label
    db.commit()
    db.refresh(row)
    return row

@app.get("/predictions", response_model=list[PredictionResponse])
def list_predictions(db: Session = Depends(get_db)):
    rows = db.query(Prediction).order_by(Prediction.id.desc()).limit(20).all()
    return rows