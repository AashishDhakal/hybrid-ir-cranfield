from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SearchTiming(BaseModel):
    preprocess_ms: float = 0.0
    bm25_ms: float = 0.0
    dense_retrieval_ms: float = 0.0
    cross_encoder_ms: float = 0.0
    total_ms: float = 0.0


class SearchResultItem(BaseModel):
    id: str
    title: str
    score: float
    timing: SearchTiming


class BenchmarkModelMetrics(BaseModel):
    model: str
    precision_at_10: float
    recall_at_20: float
    map: float = Field(..., description="Mean Average Precision")
    ndcg_at_20: float
    avg_latency_ms: float
    total_time_ms: float


class BenchmarkResponse(BaseModel):
    results: List[BenchmarkModelMetrics]
