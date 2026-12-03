from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, validator
from model import analyze_behavior

app = FastAPI(title="Blue Hour Labs — Behavior Analyzer")

# Allow requests from your React frontend (adjust origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*", "null"],
    allow_origin_regex=".*",
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str

    @validator("text")
    def text_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError("Text must not be empty.")
        if len(v) > 2000:
            raise ValueError("Text must be under 2000 characters.")
        return v.strip()


class PatternResult(BaseModel):
    name: str
    description: str
    score: float
    band: str


class AnalyzeResponse(BaseModel):
    patterns: list[PatternResult]


@app.get("/")
def root():
    return {"status": "Blue Hour Labs API is running"}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    try:
        results = analyze_behavior(request.text)
        return {"patterns": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
