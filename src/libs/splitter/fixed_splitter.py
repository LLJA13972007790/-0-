"""固定大小分割器实现。"""

import hashlib
from typing import Any

from src.core.settings import Settings, SplitterConfig
from src.ingestion.models import Chunk, Document
from src.libs.splitter.base_splitter import BaseSplitter, SplitResult


class FixedSplitter(BaseSplitter):
    """固定大小的文档分割器。

    将文本分割成恰好 chunk_size 大小的块（最后一块除外）。
    """

    def __init__(self, config: SplitterConfig | None = None):
        """初始化固定分割器。"""
        self.config = config or SplitterConfig()
        self._chunk_size = self.config.chunk_size or 500

    @property
    def chunk_size(self) -> int:
        """获取块大小。"""
        return self._chunk_size

    def split_document(self, document: Document, trace: Any | None = None) -> SplitResult:
        """将 Document 分割成固定大小的 Chunks。

        Args:
            document: 要分割的 Document 实例。
            trace: 可选的追踪上下文。

        Returns:
            包含偏移量信息的 Chunk 列表的 SplitResult。
        """
        self._validate_input(document.text)

        if not document.text:
            return SplitResult(chunks=[], metadata={"splitter": "fixed"})

        chunks = []
        offset = 0
        while offset < len(document.text):
            chunk_text = document.text[offset : offset + self._chunk_size]
            if not chunk_text.strip():
                offset += self._chunk_size
                continue

            chunk = Chunk(
                id=f"chunk_{hashlib.sha256(chunk_text.encode()).hexdigest()[:16]}",
                text=chunk_text,
                metadata={
                    **document.metadata,
                    "splitter": "fixed",
                    "source_document_id": document.id,
                },
                start_offset=offset,
                end_offset=offset + len(chunk_text),
            )
            chunks.append(chunk)
            offset += self._chunk_size

        return SplitResult(
            chunks=chunks,
            metadata={
                "splitter": "fixed",
                "chunk_size": self._chunk_size,
                "total_chunks": len(chunks),
            },
        )


def create_splitter(settings: Settings | None = None) -> BaseSplitter:
    """创建固定分割器实例。"""
    if settings and hasattr(settings, "splitter"):
        return FixedSplitter(settings.splitter)
    return FixedSplitter()