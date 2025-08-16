import os
import re
import json
import time
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Lazy-import sentence-transformers where needed to avoid heavy deps during simple tests


DATA_DIR = os.environ.get(
    "DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
)


def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_filename(doc_id: int, text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())[:5]
    head = "_".join(words) if words else "doc"
    return f"{doc_id}_{head}.txt"


def parse_cran_documents(cran_path: str) -> List[Dict[str, str]]:
    with open(cran_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    docs: List[Dict[str, str]] = []
    # Split on start-of-file or newline before .I
    parts = re.split(r"(?:^|\n)\.I ", raw)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = re.match(r"(\d+)([\s\S]*)", part)
        if not m:
            continue
        doc_id = int(m.group(1))
        body = m.group(2)
        # Extract sections .T (title) and .W (text)
        title_match = re.search(r"\n\.T\n([\s\S]*?)(\n\.[ABW]\n|\Z)", body)
        text_match = re.search(r"\n\.W\n([\s\S]*?)\Z", body)
        title = title_match.group(1).strip().replace("\n", " ") if title_match else ""
        text = text_match.group(1).strip().replace("\n", " ") if text_match else body
        docs.append({"id": str(doc_id), "title": title, "text": text})
    return docs


def parse_cran_queries(qry_path: str) -> List[Tuple[str, str]]:
    with open(qry_path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    queries: List[Tuple[str, str]] = []
    parts = re.split(r"(?:^|\n)\.I ", raw)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = re.match(r"(\d+)([\s\S]*)", part)
        if not m:
            continue
        q_id = m.group(1)
        body = m.group(2)
        text_match = re.search(r"\n\.W\n([\s\S]*?)\Z", body)
        qtext = text_match.group(1).strip().replace("\n", " ") if text_match else body
        queries.append((q_id, qtext))
    return queries


def parse_cran_qrels(qrel_path: str) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrel_path, "r", encoding="utf-8", errors="ignore") as f:
        line_count = 0
        for line in f:
            line_count += 1
            parts = line.strip().split()
            if len(parts) >= 4:
                qid, _, docid, rel = parts[:4]
                qrels.setdefault(qid, {})[str(int(docid))] = int(rel)
            elif len(parts) == 3:  # Some formats have 3 columns
                qid, docid, rel = parts
                qrels.setdefault(qid, {})[str(int(docid))] = int(rel)
    return qrels


class TextPreprocessor:
    def __init__(self) -> None:
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt")
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError:
            nltk.download("stopwords")
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet")
        try:
            nltk.data.find("corpora/omw-1.4")
        except LookupError:
            nltk.download("omw-1.4")

        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()

    def preprocess(self, text: str) -> List[str]:
        # Enhanced preprocessing with stemming for better term matching
        text = text.lower()
        # Only remove basic punctuation, keep hyphens and numbers
        text = re.sub(r'[^\w\s\-]', ' ', text)
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Only filter out tiny words and the most basic stop words
        minimal_stops = {'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        tokens = [t for t in text.split() if len(t) > 2 and t not in minimal_stops]
        
        # Apply Porter stemming for better term matching
        stemmed_tokens = [self.stemmer.stem(token) for token in tokens]
        return stemmed_tokens
    
    def expand_query(self, query_tokens: List[str], top_docs: List[str], expansion_terms: int = 8) -> List[str]:
        """Enhanced query expansion with better term selection"""
        if not top_docs:
            return query_tokens
            
        # Use top 5 documents for richer expansion context
        combined_text = ' '.join(top_docs[:5])
        expanded_tokens = self.preprocess(combined_text)
        
        # Count term frequencies, exclude query terms
        from collections import Counter
        term_counts = Counter(expanded_tokens)
        query_set = set(query_tokens)
        
        # Better expansion term selection
        expansion_candidates = []
        for term, count in term_counts.items():
            if (term not in query_set and 
                len(term) > 3 and 
                count >= 2 and  # Must appear in multiple contexts
                not term.isdigit()):  # Exclude pure numbers
                expansion_candidates.append((term, count))
        
        expansion_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Add more expansion terms for richer queries
        expansion = [term for term, _ in expansion_candidates[:expansion_terms]]
        return query_tokens + expansion


@dataclass
class SearchResult:
    doc_id: str
    filename: str
    title: str
    score: float


class IRSystem:
    def __init__(self, data_dir: str = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.docs_dir = os.path.join(self.data_dir, "docs")
        self.indices_dir = os.path.join(self.data_dir, "indices")
        safe_mkdir(self.docs_dir)
        safe_mkdir(self.indices_dir)

        self.preprocessor = TextPreprocessor()

        # Placeholders
        self.doc_ids: List[str] = []
        self.filenames: List[str] = []
        self.titles: List[str] = []
        self.texts: List[str] = []
        self.tokens_list: List[List[str]] = []

        self.bm25: Optional[BM25Okapi] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None

        self.sbert: Optional[object] = None
        self.cross_encoder: Optional[object] = None
        self.embeddings: Optional[np.ndarray] = None

        self.metadata_path = os.path.join(self.indices_dir, "metadata.json")
        self.bm25_path = os.path.join(self.indices_dir, "bm25.pkl")
        self.tfidf_path = os.path.join(self.indices_dir, "tfidf.pkl")
        self.emb_path = os.path.join(self.indices_dir, "embeddings.npy")

    # --------------------- Data Preparation ---------------------
    def prepare(self) -> None:
        # If already prepared, load
        if (
            os.path.exists(self.metadata_path)
            and os.path.exists(self.bm25_path)
            and os.path.exists(self.tfidf_path)
        ):
            self._load_indices()
            # Try to load embeddings if available
            if os.path.exists(self.emb_path):
                self.embeddings = np.load(self.emb_path)
            return

        cran_all = os.path.join(self.data_dir, "cran.all.1400")
        if not os.path.exists(cran_all):
            raise FileNotFoundError(
                f"Missing {cran_all}. Place Cranfield files in data/ directory."
            )

        docs = parse_cran_documents(cran_all)

        # Split and write with required filename pattern
        self.doc_ids = []
        self.filenames = []
        self.titles = []
        self.texts = []

        for d in docs:
            doc_id = int(d["id"])
            title = d.get("title", "").strip()
            text = d.get("text", "").strip()
            content_for_name = title if title else text
            fname = normalize_filename(doc_id, content_for_name)
            with open(os.path.join(self.docs_dir, fname), "w", encoding="utf-8") as wf:
                wf.write(text)
            self.doc_ids.append(str(doc_id))
            self.filenames.append(fname)
            self.titles.append(title)
            self.texts.append(text)

        # Tokenize for BM25
        self.tokens_list = [self.preprocessor.preprocess(t) for t in self.texts]
        # Tune BM25 parameters for academic text: higher k1 for term frequency, lower b for length normalization
        self.bm25 = BM25Okapi(self.tokens_list, k1=1.6, b=0.4)

        # TF-IDF on pretokenized docs by joining tokens
        documents_as_strings = [" ".join(tokens) for tokens in self.tokens_list]
        # Handle case where all documents might contain only stop words
        if not any(doc.strip() for doc in documents_as_strings):
            # If all documents are empty after preprocessing, use original texts
            documents_as_strings = self.texts
            self.tfidf_vectorizer = TfidfVectorizer(min_df=1)
        else:
            self.tfidf_vectorizer = TfidfVectorizer(
                lowercase=False, token_pattern=r"(?u)\b\w+\b", min_df=1
            )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(documents_as_strings)

        # Save indices
        meta = {
            "doc_ids": self.doc_ids,
            "filenames": self.filenames,
            "titles": self.titles,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf)
        with open(self.bm25_path, "wb") as bf:
            pickle.dump(self.bm25, bf)
        with open(self.tfidf_path, "wb") as tf:
            pickle.dump(
                {
                    "vectorizer": self.tfidf_vectorizer,
                    "matrix": self.tfidf_matrix,
                },
                tf,
            )

        # Optional: build embeddings
        try:
            from sentence_transformers import SentenceTransformer

            # Use SPECTER for scientific paper embeddings
            self.sbert = SentenceTransformer("allenai/specter")
            self.embeddings = self.sbert.encode(
                self.texts, show_progress_bar=True, normalize_embeddings=True
            )
            np.save(self.emb_path, self.embeddings)
        except Exception as e:
            print("Embedding build skipped due to error:", e)

    def _load_indices(self) -> None:
        with open(self.metadata_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        self.doc_ids = meta["doc_ids"]
        self.filenames = meta["filenames"]
        self.titles = meta["titles"]
        # texts are needed for cross-encoder; load from files
        self.texts = []
        for fname in self.filenames:
            with open(
                os.path.join(self.docs_dir, fname),
                "r",
                encoding="utf-8",
                errors="ignore",
            ) as rf:
                self.texts.append(rf.read())
        with open(self.bm25_path, "rb") as bf:
            self.bm25 = pickle.load(bf)
        with open(self.tfidf_path, "rb") as tf:
            d = pickle.load(tf)
            self.tfidf_vectorizer = d["vectorizer"]
            self.tfidf_matrix = d["matrix"]

    # --------------------- Retrieval APIs ---------------------
    def _ensure_dense_models(self) -> None:
        from sentence_transformers import SentenceTransformer, CrossEncoder

        if self.sbert is None:
            # Use SciBERT for better scientific text understanding
            self.sbert = SentenceTransformer("allenai/specter")
        if self.cross_encoder is None:
            self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def search_bm25(
        self, query: str, top_k: int = 100, use_expansion: bool = True
    ) -> Tuple[List[SearchResult], Dict[str, float]]:
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        q_tokens = self.preprocessor.preprocess(query)
        timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

        # Initial search
        t1 = time.perf_counter()
        assert self.bm25 is not None
        scores = self.bm25.get_scores(q_tokens)
        
        # Query expansion using pseudo-relevance feedback
        if use_expansion:
            initial_indices = np.argsort(scores)[::-1][:5]  # Top 5 for expansion
            top_docs = [self.texts[idx] for idx in initial_indices]
            expanded_tokens = self.preprocessor.expand_query(q_tokens, top_docs)
            
            # Re-search with expanded query
            if len(expanded_tokens) > len(q_tokens):
                expanded_scores = self.bm25.get_scores(expanded_tokens)
                # Combine original and expanded scores
                scores = 0.7 * scores + 0.3 * expanded_scores
                
        indices = np.argsort(scores)[::-1][:top_k]
        timings["bm25_ms"] = (time.perf_counter() - t1) * 1000.0

        results: List[SearchResult] = []
        for idx in indices:
            results.append(
                SearchResult(
                    doc_id=self.doc_ids[idx],
                    filename=self.filenames[idx],
                    title=self.titles[idx],
                    score=float(scores[idx]),
                )
            )
        timings["total_ms"] = timings.get("preprocess_ms", 0.0) + timings.get(
            "bm25_ms", 0.0
        )
        return results, timings

    def search_hybrid(
        self, query: str, top_k: int = 100
    ) -> Tuple[List[SearchResult], Dict[str, float]]:
        timings: Dict[str, float] = {}
        # Preprocess
        t0 = time.perf_counter()
        q_tokens = self.preprocessor.preprocess(query)
        timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

        # BM25 candidates
        t1 = time.perf_counter()
        assert self.bm25 is not None
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k]
        timings["bm25_ms"] = (time.perf_counter() - t1) * 1000.0

        # Dense candidates
        t2 = time.perf_counter()
        self._ensure_dense_models()
        assert self.sbert is not None
        if self.embeddings is None:
            self.embeddings = self.sbert.encode(
                self.texts, show_progress_bar=False, normalize_embeddings=True
            )
        query_vec = self.sbert.encode(
            [query], show_progress_bar=False, normalize_embeddings=True
        )
        sims = self.embeddings @ query_vec[0].T
        dense_top_idx = np.argsort(sims)[::-1][:top_k]
        timings["dense_retrieval_ms"] = (time.perf_counter() - t2) * 1000.0

        # Reciprocal Rank Fusion (RRF) - proven effective for hybrid search
        def reciprocal_rank_fusion(rankings: List[List[int]], k: float = 60.0) -> List[int]:
            rrf_scores = {}
            for ranking in rankings:
                for rank, doc_id in enumerate(ranking):
                    score = 1.0 / (k + rank + 1)
                    rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + score
            return sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        
        # Apply RRF to BM25 and dense rankings
        bm25_ranking = list(bm25_top_idx)
        dense_ranking = list(dense_top_idx)
        candidate_indices = reciprocal_rank_fusion([bm25_ranking, dense_ranking])
        
        # Take top candidates for reranking
        candidate_indices = candidate_indices[:min(len(candidate_indices), top_k * 2)]

        # Cross-encoder rerank
        t3 = time.perf_counter()
        assert self.cross_encoder is not None
        pairs = [(query, self.texts[i]) for i in candidate_indices]
        ce_scores = self.cross_encoder.predict(pairs)
        order = np.argsort(ce_scores)[::-1]
        order = order[:top_k]
        top_idx = [candidate_indices[i] for i in order]
        timings["cross_encoder_ms"] = (time.perf_counter() - t3) * 1000.0

        results: List[SearchResult] = []
        for rank_pos, idx in enumerate(top_idx):
            score = float(ce_scores[order[rank_pos]])
            results.append(
                SearchResult(
                    doc_id=self.doc_ids[idx],
                    filename=self.filenames[idx],
                    title=self.titles[idx],
                    score=score,
                )
            )
        timings["total_ms"] = (
            timings.get("preprocess_ms", 0.0)
            + timings.get("bm25_ms", 0.0)
            + timings.get("dense_retrieval_ms", 0.0)
            + timings.get("cross_encoder_ms", 0.0)
        )
        return results, timings

    # --------------------- Benchmark helpers ---------------------
    def get_doc_index_by_id(self, doc_id: str) -> Optional[int]:
        try:
            return self.doc_ids.index(doc_id)
        except ValueError:
            return None
