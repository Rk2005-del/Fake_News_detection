from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import joblib
from .model import NewsInput
# Create router
router = APIRouter(
    prefix="/prediction",
    tags=["Fake News Prediction"]
)

# Load trained model and TF-IDF
model = joblib.load("models/best_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
# Prediction API
@router.post("/predict")
def predict_news(data: NewsInput):

    if not data.text.strip():
        raise HTTPException(
            status_code=400,
            detail="News text cannot be empty"
        )

    # Convert text into numerical features
    vector = tfidf.transform([data.text])

    # Predict
    prediction = model.predict(vector)[0]

    return {
        "news": data.text,
        "prediction": int(prediction)
    }

