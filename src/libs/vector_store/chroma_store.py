"""Chroma vector store implementation."""

from pathlib import Path
from typing import Any

from src.core.settings import VectorStoreConfig
from src.libs.vector_store.base_vector_store import BaseVectorStore, VectorRecord, QueryResult


class ChromaStore(BaseVectorStore):
    """ChromaDB vector store implementation.

    Provides upsert and query functionality using ChromaDB.
    """

    def __init__(self, config: VectorStoreConfig):
        """Initialize ChromaStore.

        Args:
            config: VectorStoreConfig with persist_directory, collection_name, etc.
        """
        self.config = config
        self._client = None
        self._collection = None

    def _get_collection(self):
        """Get or create ChromaDB collection."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings
            except ImportError:
                raise ImportError(
                    "ChromaDB is not installed. Install with: pip install chromadb"
                )

            persist_directory = self.config.persist_directory or "data/db/chroma"
            Path(persist_directory).mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.config.collection_name or "default"
            )

        return self._collection

    def upsert(self, records: list[VectorRecord], trace: Any | None = None) -> None:
        """Insert or update records in ChromaDB.

        Args:
            records: List of VectorRecord to upsert.
            trace: Optional trace context.

        Raises:
            ValueError: If record format is invalid.
            RuntimeError: If upsert operation fails.
        """
        self._validate_records(records)

        if not records:
            return

        collection = self._get_collection()

        ids = [r.id for r in records]
        embeddings = [r.vector for r in records]
        documents = [r.text for r in records if r.text is not None]
        metadatas = [r.metadata for r in records if r.metadata is not None]

        # For records without text, use empty string
        if len(documents) < len(records):
            documents = [r.text if r.text is not None else "" for r in records]

        try:
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas if metadatas else None,
            )
        except Exception as e:
            raise RuntimeError(f"ChromaDB upsert failed: {e}") from e

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> QueryResult:
        """Query ChromaDB for similar records.

        Args:
            vector: Query vector.
            top_k: Number of results to return.
            filters: Optional metadata filters.
            trace: Optional trace context.

        Returns:
            QueryResult with matched records and scores.

        Raises:
            ValueError: If query format is invalid.
            RuntimeError: If query operation fails.
        """
        self._validate_vector(vector)

        collection = self._get_collection()

        try:
            results = collection.query(
                query_embeddings=[vector],
                n_results=top_k,
                where=filters,
            )

            records = []
            scores = []

            if results and results["ids"] and len(results["ids"]) > 0:
                for i, doc_id in enumerate(results["ids"][0]):
                    record = VectorRecord(
                        id=doc_id,
                        vector=results["embeddings"][0][i] if results.get("embeddings") else [],
                        text=results["documents"][0][i] if results.get("documents") else None,
                        metadata=results["metadatas"][0][i] if results.get("metadatas") else None,
                    )
                    records.append(record)
                    # ChromaDB returns distances, convert to scores
                    distance = results["distances"][0][i] if results.get("distances") else 0.0
                    scores.append(1.0 / (1.0 + distance))

            return QueryResult(records=records, scores=scores)

        except Exception as e:
            raise RuntimeError(f"ChromaDB query failed: {e}") from e

    def close(self) -> None:
        """Close the ChromaDB client."""
        self._client = None
        self._collection = None


def create_vector_store(config: VectorStoreConfig) -> BaseVectorStore:
    """Create a ChromaStore instance."""
    return ChromaStore(config)