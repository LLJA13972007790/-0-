"""Embedding 抽象层和工厂类。"""

from src.libs.embedding.base_embedding import BaseEmbedding, EmbeddingResult
from src.libs.embedding.embedding_factory import EmbeddingFactory

__all__ = ["BaseEmbedding", "EmbeddingResult", "EmbeddingFactory"]