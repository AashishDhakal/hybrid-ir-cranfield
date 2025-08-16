import os
import tempfile
from app.models import IRSystem


CRAN_SAMPLE = """
.I 1
.T
On the model of aircraft wings
.W
This document discusses models of aircraft wings and airflow.
.I 2
.T
Jet engine performance study
.W
A study on performance and efficiency of modern jet engines.
""".strip()


def write_file(path: str, content: str):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def test_bm25_search_with_minimal_corpus():
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = os.path.join(tmp, "data")
        docs_dir = os.path.join(data_dir, "docs")
        indices_dir = os.path.join(data_dir, "indices")
        os.makedirs(docs_dir, exist_ok=True)
        os.makedirs(indices_dir, exist_ok=True)

        cran_path = os.path.join(data_dir, "cran.all.1400")
        write_file(cran_path, CRAN_SAMPLE)

        # ensure env var directs IRSystem to our temp dir
        os.environ["DATA_DIR"] = data_dir
        ir = IRSystem(data_dir=data_dir)
        ir.prepare()

        results, timings = ir.search_bm25("aircraft wings model", top_k=5)
        assert len(results) >= 1
        # top result should be related to doc 1 (aircraft wings)
        assert any(r.doc_id == "1" for r in results[:2])
        assert "bm25_ms" in timings and "total_ms" in timings
