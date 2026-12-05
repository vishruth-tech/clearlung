from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class PredictionResponse(BaseModel):
    """Exact JSON shape returned by /predict, /feedback, and /predictions."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    label: Literal["NORMAL", "PNEUMONIA"]
    confidence: float = Field(ge=0.0, le=1.0)
    p_pneumonia: float = Field(ge=0.0, le=1.0)
    correct_label: Literal["NORMAL", "PNEUMONIA"] | None = None
    created_at: datetime

class FeedbackRequest(BaseModel):
    """Exact JSON shape a user must send to POST /feedback."""
    prediction_id: int = Field(gt=0)
    correct_label: Literal["NORMAL", "PNEUMONIA"]