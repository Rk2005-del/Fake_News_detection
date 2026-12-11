from fastapi import FastAPI
from backend_pr.backend import router as prediction_router

app = FastAPI(
    title="Fake News Detection API",
    description="ML-based Fake News Classification"
)

# Register prediction router
app.include_router(prediction_router)


@app.get("/")
def home():
    return {
        "message": "Fake News Detection API is running"
    }