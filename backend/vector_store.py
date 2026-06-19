"""Vector ingestion and semantic search over production binder text fields."""

from __future__ import annotations

import csv
from pathlib import Path

from backend.quiet import configure_quiet_terminal

configure_quiet_terminal()
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    DATA_DIR,
    EMBEDDING_PROVIDER,
    HF_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    RAG_TEXT_COLUMNS,
)
from backend.data_loaders import make_citation


def _get_embeddings():
    if EMBEDDING_PROVIDER == "openai" and OPENAI_API_KEY:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)


def _row_primary_key(filename: str, row: dict[str, str]) -> str:
    pk_map = {
        "film_budget.csv": "budget_id",
        "shooting_schedule.csv": "schedule_id",
        "legal_location_agreements.csv": "agreement_id",
        "talent_contracts.csv": "contract_id",
        "talent_availability_roster.csv": "roster_id",
    }
    return row.get(pk_map[filename], "")


def build_documents_from_csvs(data_dir: Path | None = None) -> list[Document]:
    """Extract text-heavy cells from CSVs and wrap them as LangChain Documents."""
    root = data_dir or DATA_DIR
    documents: list[Document] = []

    for filename, columns in RAG_TEXT_COLUMNS.items():
        path = root / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_index, row in enumerate(reader):
                row_id = _row_primary_key(filename, row)
                for column in columns:
                    value = (row.get(column) or "").strip()
                    if not value:
                        continue
                    text = f"[{filename}] {column}: {value}"
                    if filename == "shooting_schedule.csv":
                        scene = row.get("scene_number", "")
                        location = row.get("location_name", "")
                        text = (
                            f"Scene {scene} at {location}. {column}: {value}"
                        )
                    elif filename == "legal_location_agreements.csv":
                        loc = row.get("location_name", "")
                        text = f"Location {loc}. {column}: {value}"
                    elif filename in {
                        "talent_contracts.csv",
                        "talent_availability_roster.csv",
                    }:
                        talent = row.get("talent_name", "")
                        text = f"Talent {talent}. {column}: {value}"

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source_file": filename,
                                "row_id": row_id,
                                "row_index": row_index,
                                "attribute": column,
                                "excerpt": value[:500],
                            },
                        )
                    )

    # Composite row-level documents for richer retrieval context.
    for filename in RAG_TEXT_COLUMNS:
        path = root / filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row_index, row in enumerate(reader):
                parts = [
                    f"{col}: {row[col]}"
                    for col in RAG_TEXT_COLUMNS[filename]
                    if (row.get(col) or "").strip()
                ]
                if not parts:
                    continue
                composite = " | ".join(parts)
                documents.append(
                    Document(
                        page_content=f"[{filename}] row summary: {composite}",
                        metadata={
                            "source_file": filename,
                            "row_id": _row_primary_key(filename, row),
                            "row_index": row_index,
                            "attribute": "row_summary",
                            "excerpt": composite[:500],
                        },
                    )
                )
    return documents


class VectorStoreManager:
    """Manages ChromaDB persistence and semantic retrieval."""

    def __init__(self, persist_directory: Path | None = None):
        self.persist_directory = persist_directory or CHROMA_DIR
        self._embeddings = None
        self._vectorstore = None

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = _get_embeddings()
        return self._embeddings

    def ingest(self, force: bool = False) -> int:
        """Chunk documents, embed, and persist to ChromaDB. Returns chunk count."""
        from langchain_chroma import Chroma

        if self.persist_directory.exists() and not force:
            self._vectorstore = Chroma(
                collection_name=CHROMA_COLLECTION,
                embedding_function=self.embeddings,
                persist_directory=str(self.persist_directory),
            )
            return self._vectorstore._collection.count()  # type: ignore[attr-defined]

        raw_docs = build_documents_from_csvs()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=60,
            separators=["\n", ". ", " | ", " ", ""],
        )
        chunks = splitter.split_documents(raw_docs)

        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            collection_name=CHROMA_COLLECTION,
            persist_directory=str(self.persist_directory),
        )
        return len(chunks)

    @property
    def vectorstore(self):
        if self._vectorstore is None:
            self.ingest(force=False)
        return self._vectorstore

    def search(
        self,
        query: str,
        k: int = 5,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic search returning grounded citation dicts."""
        kwargs: dict[str, Any] = {"k": k}
        if source_filter:
            kwargs["filter"] = {"source_file": source_filter}

        try:
            results = self.vectorstore.similarity_search_with_score(
                query, **kwargs
            )
        except Exception:
            results = self.vectorstore.similarity_search_with_score(query, k=k)

        citations: list[dict[str, Any]] = []
        for doc, score in results:
            meta = doc.metadata
            citations.append(
                {
                    **make_citation(
                        {
                            "_source_file": meta.get("source_file", ""),
                            "_row_id": meta.get("row_id", ""),
                            "_row_index": meta.get("row_index", -1),
                        },
                        meta.get("attribute", "content"),
                        meta.get("excerpt", doc.page_content),
                    ),
                    "score": round(float(score), 4),
                    "content": doc.page_content,
                }
            )
        return citations


def ingest_production_binders(force: bool = False) -> int:
    """Convenience entry point for ingestion."""
    manager = VectorStoreManager()
    return manager.ingest(force=force)


if __name__ == "__main__":
    count = ingest_production_binders(force=True)
    print(f"Ingested {count} vector chunks into {CHROMA_DIR}")
