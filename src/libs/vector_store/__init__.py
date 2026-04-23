"""VectorStore 抽象层和工厂类。"""

from src.libs.vector_store.base_vector_store import BaseVectorStore, VectorRecord, QueryResult
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

__all__ = ["BaseVectorStore", "VectorRecord", "QueryResult", "VectorStoreFactory"]