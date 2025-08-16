# Cranfield IR Demo (FastAPI + Frontend)

A dockerized Information Retrieval demo using the Cranfield collection with BM25 and a Hybrid reranking pipeline (dense retrieval + cross-encoder).

## Features

- **Data preparation**: split `cran.all.1400` into `data/docs/<id>_<first-5-words>.txt`
- **Preprocessing**: lowercase, punctuation removal, tokenization, stopword removal, lemmatization
- **Retrieval**: BM25 (rank-bm25) and optional dense retrieval (Sentence-BERT) + Cross-Encoder reranking
- **API (FastAPI)**:
  - `GET /search?query=...&model=bm25|hybrid`
  - `POST /benchmark` (runs all queries and reports P@10, R@20, MAP, NDCG@20, latency)
- **Frontend** (Node static server + Chart.js): query UI, side-by-side BM25 and Hybrid results, benchmark charts
- **Dockerized**: single command brings up API (8000) and UI (3000)

## Project Structure

```
/app
  ├ main.py
  ├ models.py
  ├ schemas.py
  └ benchmarks.py
/data
  ├ cran.all.1400
  ├ cran.qry
  ├ cranqrel
  ├ indices/
  └ docs/
/frontend
  ├ package.json
  ├ src/server.js
  └ public/index.html
Dockerfile
docker-compose.yml
requirements.txt
README.md
```

## Setup

1. Place Cranfield files in `data/`:
   - `data/cran.all.1400`
   - `data/cran.qry`
   - `data/cranqrel`

2. Build and run:

```bash
docker-compose up --build
```

- API: `http://localhost:8000/docs`
- UI: `http://localhost:3000`

On the first run, the backend will:
- Split and rename docs into `data/docs/`
- Build BM25 and TF-IDF indices into `data/indices/`
- Optionally build dense embeddings (download model on demand)

Subsequent runs will load prebuilt assets.

## API

- `GET /search` query params:
  - `query`: text
  - `model`: `bm25` or `hybrid`

- `POST /benchmark` runs all 225 queries using `cranqrel` relevance.

## Testing

Basic unit tests are included for preprocessing and metrics. Run locally:

```bash
pip install -r requirements.txt
pytest -q
```

## Notes

- The hybrid pipeline downloads models (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) on first use. Images try to cache these during build.
- If you want a lighter image, you can use only BM25 by avoiding the Hybrid mode in the UI.
