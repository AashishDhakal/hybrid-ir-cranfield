import os
import time
from typing import List, Literal

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from .models import IRSystem, parse_cran_queries, parse_cran_qrels
from .schemas import (
    SearchResultItem,
    SearchTiming,
    BenchmarkResponse,
    BenchmarkModelMetrics,
)
from .benchmarks import precision_at_k, recall_at_k, average_precision, ndcg_at_k


app = FastAPI(title="Cranfield IR Demo", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ir = IRSystem()


@app.on_event("startup")
def startup_event() -> None:
    """Preload indices and embeddings on app startup.

    - Splits and renames Cranfield documents to `data/docs/<id>_<first-5-words>.txt`
    - Builds or loads BM25 and TF-IDF indices under `data/indices/`
    - Optionally builds/loads dense embeddings
    """
    ir.prepare()


@app.get("/search", response_model=List[SearchResultItem])
def search(
    query: str = Query(..., description="Search query"),
    model: Literal["bm25", "hybrid"] = "bm25",
):
    """Search endpoint.

    - model=bm25: retrieve top-100 via BM25
    - model=hybrid: union BM25 and dense top-100, rerank with a cross-encoder
    Returns a JSON list of items with id (renamed filename), title, score, and timing.
    """
    if model == "bm25":
        results, timings = ir.search_bm25(query, top_k=100)
    else:
        results, timings = ir.search_hybrid(query, top_k=100)
    timing_obj = SearchTiming(**{k: float(v) for k, v in timings.items()})
    return [
        SearchResultItem(id=r.filename, title=r.title, score=r.score, timing=timing_obj)
        for r in results
    ]


@app.post("/benchmark", response_model=BenchmarkResponse)
def benchmark():
    """Run the 225 Cranfield queries and compute metrics per model.

    Metrics: Precision@10, Recall@20, MAP, NDCG@20, Average latency. Returns a summary JSON.
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    qry_path = os.path.join(data_dir, "cran.qry")
    qrel_path = os.path.join(data_dir, "cranqrel")

    queries = parse_cran_queries(qry_path)
    qrels = parse_cran_qrels(qrel_path)

    def evaluate(model_name: str):
        p10_list: List[float] = []
        r20_list: List[float] = []
        ap_list: List[float] = []
        ndcg20_list: List[float] = []
        latencies: List[float] = []

        t_model_start = time.perf_counter()
        query_count = 0
        for qid, qtext in queries:
            query_count += 1
            if model_name == "bm25":
                res, t = ir.search_bm25(qtext, top_k=100)
            else:
                res, t = ir.search_hybrid(qtext, top_k=100)

            preds = [r.doc_id for r in res]
            # Convert qid to match qrels format (remove leading zeros)
            qid_normalized = str(int(qid))
            gold_rels = qrels.get(qid_normalized, {})
            relevant = [d for d, rel in gold_rels.items() if rel > 0]
            
            # Remove debug output for cleaner production logs

            p10_list.append(precision_at_k(preds, relevant, 10))
            r20_list.append(recall_at_k(preds, relevant, 20))
            ap_list.append(average_precision(preds, relevant))
            ndcg20_list.append(ndcg_at_k(preds, gold_rels, 20))
            latencies.append(float(t.get("total_ms", 0.0)))

        total_time_ms = (time.perf_counter() - t_model_start) * 1000.0
        return BenchmarkModelMetrics(
            model=model_name,
            precision_at_10=float(sum(p10_list) / max(1, len(p10_list))),
            recall_at_20=float(sum(r20_list) / max(1, len(r20_list))),
            map=float(sum(ap_list) / max(1, len(ap_list))),
            ndcg_at_20=float(sum(ndcg20_list) / max(1, len(ndcg20_list))),
            avg_latency_ms=float(sum(latencies) / max(1, len(latencies))),
            total_time_ms=float(total_time_ms),
        )

    bm25_metrics = evaluate("bm25")
    hybrid_metrics = evaluate("hybrid")
    return BenchmarkResponse(results=[bm25_metrics, hybrid_metrics])
