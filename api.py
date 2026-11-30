"""
LinguaLens REST API (FastAPI).

Run with:
    uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from lingualens.comparator import compare_texts
from lingualens.pipeline import LinguaLensEngine

app = FastAPI(
    title="LinguaLens Intelligence API",
    version="2.0.0",
    description="Multilingual ABSA, Multi-Target Stance, 6-Emotion VAD & Discourse API",
)

_engine = LinguaLensEngine()


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input review or opinion text")
    targets: str | list[str] | None = Field(default=None, description="Optional target(s) for stance detection")
    enable_transformers: bool = Field(default=False, description="Use DeBERTa/BART-MNLI if installed")


class CompareRequest(BaseModel):
    text_a: str = Field(..., min_length=1)
    text_b: str = Field(..., min_length=1)
    label_a: str = "Source A"
    label_b: str = "Source B"
    targets: str | list[str] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "LinguaLens", "version": "2.0.0"}


@app.post("/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    eng = _engine if not req.enable_transformers else LinguaLensEngine(model=_engine.model, enable_transformers=True)
    return eng.analyze(req.text, targets=req.targets)


@app.post("/compare")
def compare_endpoint(req: CompareRequest):
    return compare_texts(
        req.text_a,
        req.text_b,
        label_a=req.label_a,
        label_b=req.label_b,
        targets=req.targets,
        engine=_engine,
    )
