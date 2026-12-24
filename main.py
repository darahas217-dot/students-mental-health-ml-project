from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mental_health_model.pkl"
HTML_PATH = BASE_DIR / "index.html"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Could not find {MODEL_PATH.name}. Put it in the same folder as main.py."
    )

# IMPORTANT: this should be the complete fitted preprocessing + model pipeline,
# not only a model that expects already-encoded numeric columns.
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Digital Wellbeing AI",
    description="Educational student project for exploring a model-generated score.",
    version="1.0.0",
)

# These labels match the categories shown in the dataset screenshots.
GenderValue = Literal["Male", "Female"]
AcademicLevelValue = Literal["Undergraduate", "Graduate", "High School"]
PlatformValue = Literal[
    "Facebook", "LinkedIn", "Instagram", "Snapchat", "Twitter", "YouTube",
    "TikTok", "LINE", "KakaoTalk", "VKontakte", "WhatsApp", "WeChat"
]
PurposeValue = Literal["Networking", "Education", "Entertainment", "News"]
StressValue = Literal["Low", "Medium", "High", "Very High"]
CountryGroupValue = Literal[
    "Other", "Canada", "USA", "India", "Australia",
    "UK", "Germany", "France", "Mexico", "Turkey"
]


class StudentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Age: int = Field(ge=1, le=100)
    Gender: GenderValue
    Academic_Level: AcademicLevelValue
    Most_Used_Platform: PlatformValue
    Purpose_Of_Use: PurposeValue
    Avg_Daily_Usage_Hours: float = Field(ge=0, le=24)
    Daily_Unlocks: int = Field(ge=0)
    Study_Hours: float = Field(ge=0, le=24)
    Physical_Activity_Hours: float = Field(ge=0, le=24)
    Sleep_Hours_Per_Night: float = Field(ge=0, le=24)
    Stress_Level: StressValue
    grouped_con: CountryGroupValue


# Keep the model's exact feature names and order.
FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Study_Hours",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
    "Stress_Level",
    "grouped con",
]


@app.get("/", include_in_schema=False)
def homepage():
    if not HTML_PATH.is_file():
        raise HTTPException(status_code=404, detail="index.html was not found.")
    return FileResponse(HTML_PATH)


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(data: StudentInput):
    try:
        values = data.model_dump()
        # The trained dataset column contains a space, while the API field
        # uses an underscore because it is easier to work with in JSON.
        values["grouped con"] = values.pop("grouped_con")

        input_df = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(input_df)[0])

        return {"mental_health_score": round(prediction, 2)}
    except Exception as exc:
        # Keep the detailed exception in the server terminal, not in the browser.
        print(f"Prediction failed: {type(exc).__name__}: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the server terminal and confirm that "
                   "the saved model is the complete pipeline trained with these features."
        ) from exc
