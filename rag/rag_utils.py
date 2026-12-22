"""rag_utils.py — RAG : base de connaissances médicales (FAISS) à sources vérifiables.

Les passages proviennent du fichier rag/data/medical_sources.json : chaque fiche
possède un titre, un éditeur, une URL et une date de publication vérifiables.
FAISS reste inchangé ; seules les métadonnées des Documents sont enrichies.
"""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SOURCES_PATH = Path(__file__).resolve().parent / "data" / "medical_sources.json"


def _load_sources() -> list[dict]:
    with open(SOURCES_PATH, encoding="utf-8") as f:
        return json.load(f)


class Retriever:
    """Encapsule le modèle d'embeddings + l'index FAISS + la recherche."""

    def __init__(self, documents: list[Document], model_name: str):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        texts = [d.page_content for d in documents]
        vectors = self.model.encode(texts, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.asarray(vectors, dtype="float32"))

    def search(self, query: str, k: int = 5) -> list[Document]:
        """Renvoie les k documents les plus proches (avec leurs métadonnées)."""
        q = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(q, dtype="float32"), k)
        # Expose the existing FAISS scores to the UI; search and ranking are unchanged.
        return [
            self.documents[i].model_copy(update={"metadata": {
                **self.documents[i].metadata, "similarity": float(score),
            }})
            for score, i in zip(scores[0], indices[0])
            if 0 <= i < len(self.documents)
        ]


def build_retriever() -> Retriever:
    """Construit le RAG à partir des sources médicales vérifiables."""
    sources = _load_sources()
    documents = []
    for s in sources:
        documents.append(Document(
            page_content=s["passage"],
            metadata={
                "source_id": s["source_id"],
                "disease": s["disease"],
                "title": s["title"],
                "publisher": s["publisher"],
                "url": s["url"],
                "publication_date": s["publication_date"],
                "section": s["section"],
            },
        ))
    return Retriever(documents, EMBEDDING_MODEL)
