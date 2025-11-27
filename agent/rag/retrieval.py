import os
import glob
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class DocChunk:
    """
    Represents a single retrievable chunk of a document.
    """
    chunk_id: str        # e.g. "marketing_calendar.md::chunk0"
    source: str          # filename, e.g. "marketing_calendar.md"
    text: str            # the actual chunk text


class TfidfRetriever:
    """
    Simple TF-IDF based retriever over local Markdown docs.

    - Loads all .md files from docs_dir
    - Splits them into paragraph-level chunks
    - Builds a TF-IDF index
    - retrieve(query, k) => top-k chunks with scores
    """

    def __init__(
        self,
        docs_dir: str = "docs",
        min_chunk_length: int = 20,
    ):
        self.docs_dir = docs_dir
        self.min_chunk_length = min_chunk_length

        self.chunks: List[DocChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None

        self._load_and_build()

    # -----------------------------
    # Public API
    # -----------------------------
    def retrieve(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-k chunks relevant to the query.

        Returns list of:
        {
          "chunk_id": str,
          "source": str,
          "text": str,
          "score": float
        }
        """
        if not query.strip():
            return []

        if self.vectorizer is None or self.tfidf_matrix is None or len(self.chunks) == 0:
            return []

        # Encode query
        q_vec = self.vectorizer.transform([query])
        # Cosine similarity because TF-IDF vectors are L2-normalized by default
        scores = (q_vec @ self.tfidf_matrix.T).toarray()[0]

        # Get top-k indices
        k = min(k, len(self.chunks))
        top_idx = np.argsort(scores)[::-1][:k]

        results: List[Dict[str, Any]] = []
        for idx in top_idx:
            chunk = self.chunks[idx]
            score = float(scores[idx])
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "text": chunk.text,
                    "score": score,
                }
            )

        return results

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _load_and_build(self):
        """
        Load docs from self.docs_dir, chunk them, and build TF-IDF index.
        """
        self.chunks = self._load_chunks_from_docs(self.docs_dir)

        if not self.chunks:
            return

        texts = [c.text for c in self.chunks]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def _load_chunks_from_docs(self, docs_dir: str) -> List[DocChunk]:
        """
        Read all .md files under docs_dir and split into simple paragraph chunks.
        """
        chunks: List[DocChunk] = []

        pattern = os.path.join(docs_dir, "*.md")
        for filepath in glob.glob(pattern):
            filename = os.path.basename(filepath)
            source_name = os.path.splitext(filename)[0]  # e.g. "marketing_calendar"

            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # Split by double newlines or single, basic paragraph splitting
            raw_parts = [p.strip() for p in content.split("\n\n") if p.strip()]

            part_idx = 0
            for part in raw_parts:
                # Skip very short lines like headings only, unless you want them
                if len(part) < self.min_chunk_length:
                    continue

                chunk_id = f"{source_name}::chunk{part_idx}"
                chunks.append(
                    DocChunk(
                        chunk_id=chunk_id,
                        source=source_name,
                        text=part,
                    )
                )
                part_idx += 1

        return chunks
