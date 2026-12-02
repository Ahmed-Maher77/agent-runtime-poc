"""Local deterministic embedders (HashingVectorizer and TF-IDF + SVD)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from agent_runtime.embeddings.base import Embedder


class HashingEmbedder(Embedder):
    """Stateless L2-normalized hashing n-gram embedder for streaming inserts."""

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dimension = dim
        self._vectorizer = HashingVectorizer(
            n_features=dim,
            ngram_range=(1, 2),
            norm="l2",
            alternate_sign=True,
            lowercase=True,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix = self._vectorizer.transform(list(texts))
        dense = matrix.toarray().astype(np.float32)
        return [row.tolist() for row in dense]


class TfidfSvdEmbedder(Embedder):
    """TF-IDF + TruncatedSVD semantic embedder fitted on a domain corpus."""

    def __init__(self, dim: int = 48) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dimension = dim
        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True,
            stop_words="english",
        )
        self._svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, corpus: Sequence[str]) -> TfidfSvdEmbedder:
        """Fit TF-IDF vocabulary and SVD projection on a reference corpus."""
        docs = [doc for doc in corpus if doc.strip()]
        if not docs:
            raise ValueError("Cannot fit TfidfSvdEmbedder on an empty corpus")
        tfidf_matrix = self._tfidf.fit_transform(docs)
        n_samples, n_features = tfidf_matrix.shape
        if n_samples >= 3 and n_features >= 3:
            components = min(self.dimension, n_samples - 1, n_features - 1)
            self._svd = TruncatedSVD(n_components=components, random_state=42)
            self._svd.fit(tfidf_matrix)
            self.dimension = components
        else:
            self._svd = None
            self.dimension = n_features
        self._fitted = True
        return self

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._fitted:
            self.fit(texts)
        tfidf_matrix = self._tfidf.transform(list(texts))
        if self._svd is not None:
            reduced = self._svd.transform(tfidf_matrix)
        else:
            reduced = tfidf_matrix.toarray()
        normed = normalize(reduced, norm="l2").astype(np.float32)
        return [row.tolist() for row in normed]
