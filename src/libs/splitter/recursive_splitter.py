"""使用 LangChain 的递归分割器实现。"""

import hashlib
import re
from typing import Any, List, Dict, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.settings import Settings, SplitterConfig
from src.ingestion.models import Chunk, Document
from src.libs.splitter.base_splitter import BaseSplitter, SplitResult


class RecursiveSplitter(BaseSplitter):
    """使用 LangChain 的 RecursiveCharacterTextSplitter 的递归文档分割器。

    通过递归尝试不同的分隔符来分割文本，直到块足够小。
    适用于 Markdown 和代码。

    特性：
    - 保留图片引用信息到 chunk.metadata["images"]
    - 每个 chunk 的 images 列表包含在该 chunk 文本中引用的图片
    """

    # Markdown 图片引用正则: ![alt](filename)
    IMAGE_PATTERN = re.compile(r'!\[([^\]]*)\]\(([^\)]+)\)')

    def __init__(self, config: SplitterConfig | None = None):
        """初始化递归分割器。

        Args:
            config: 可选的包含 chunk_size、chunk_overlap 的 SplitterConfig。
        """
        self.config = config or SplitterConfig()
        self._chunk_size = self.config.chunk_size or 500
        self._chunk_overlap = min(
            self.config.chunk_overlap or 50,
            self._chunk_size // 2  # LangChain 要求 overlap <= chunk_size/2
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )

    @property
    def chunk_size(self) -> int:
        """获取块大小。"""
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        """获取块重叠大小。"""
        return self._chunk_overlap

    def split_document(self, document: Document, trace: Any | None = None) -> SplitResult:
        """使用 LangChain 的递归分割将 Document 分割成 Chunks。

        Args:
            document: 要分割的 Document 实例。
            trace: 可选的追踪上下文。

        Returns:
            包含偏移量信息的 Chunk 列表的 SplitResult。

        Raises:
            ValueError: 如果文档文本无效。
        """
        self._validate_input(document.text)

        if not document.text.strip():
            # 记录分割错误到 document.metadata
            document.metadata["split_error"] = "empty_text"
            document.metadata["split_error_detail"] = "文档文本为空，无法分割"
            return SplitResult(chunks=[], metadata={"splitter": "recursive", "success": False})

        try:
            # 使用 LangChain 分割文本
            texts = self._splitter.split_text(document.text)

            # 使用正确的偏移量跟踪构建 Chunks
            chunks = []
            offset = 0

            # 获取文档中的所有图片信息
            doc_images = document.metadata.get("images", [])

            for text in texts:
                # 在原始文本中查找实际起始位置
                if text in document.text[offset:]:
                    start = document.text.index(text, offset)
                else:
                    # 回退：文本可能被 LangChain 修改（例如空格规范化）
                    start = offset
                end = start + len(text)

                # 提取该 chunk 中引用的图片
                chunk_images = self._extract_chunk_images(text, doc_images)

                chunk = Chunk(
                    id=f"chunk_{hashlib.sha256(text.encode()).hexdigest()[:16]}",
                    text=text,
                    metadata={
                        **document.metadata,
                        "splitter": "recursive",
                        "source_document_id": document.id,
                        "images": chunk_images,  # 该 chunk 引用的图片列表
                    },
                    start_offset=start,
                    end_offset=end,
                )
                chunks.append(chunk)
                offset = end

            return SplitResult(
                chunks=chunks,
                metadata={
                    "splitter": "recursive",
                    "chunk_size": self._chunk_size,
                    "chunk_overlap": self._chunk_overlap,
                    "total_chunks": len(chunks),
                    "success": True,
                },
            )
        except Exception as e:
            # 记录分割错误到 document.metadata
            document.metadata["split_error"] = self._classify_error(e)
            document.metadata["split_error_detail"] = str(e)
            return SplitResult(chunks=[], metadata={"splitter": "recursive", "success": False})

    def _classify_error(self, error: Exception) -> str:
        """将错误分类为标准错误类型。

        Args:
            error: 发生的异常。

        Returns:
            标准错误类型字符串。
        """
        error_str = str(error).lower()
        if "timeout" in error_str:
            return "split_timeout"
        elif "config" in error_str or "invalid" in error_str:
            return "invalid_config"
        elif "memory" in error_str:
            return "out_of_memory"
        else:
            return "split_failed"

    def _extract_chunk_images(
        self,
        chunk_text: str,
        doc_images: List[Dict]
    ) -> List[Dict]:
        """提取 chunk 文本中引用的图片。

        通过正则匹配 chunk 中的 Markdown 图片引用 ![]()，
        然后从 doc_images 中找到对应的图片信息。

        Args:
            chunk_text: chunk 的文本内容。
            doc_images: 文档级别的图片信息列表。

        Returns:
            该 chunk 引用的图片信息列表。
        """
        if not doc_images:
            return []

        # 找出 chunk_text 中引用的所有文件名
        referenced_filenames = set()
        for match in self.IMAGE_PATTERN.finditer(chunk_text):
            referenced_filenames.add(match.group(2))

        # 从 doc_images 中筛选出在该 chunk 中引用的图片
        chunk_images = []
        for img in doc_images:
            if img.get("filename") in referenced_filenames:
                chunk_images.append(img)

        return chunk_images


def create_splitter(settings: Settings | None = None) -> BaseSplitter:
    """创建递归分割器实例。"""
    if settings and hasattr(settings, "splitter"):
        return RecursiveSplitter(settings.splitter)
    return RecursiveSplitter()


def create_splitter_with_config(config: "SplitterConfig | None" = None) -> BaseSplitter:
    """使用 SplitterConfig 创建递归分割器实例。

    Args:
        config: 可选的包含 chunk_size 和 chunk_overlap 的 SplitterConfig。

    Returns:
        RecursiveSplitter 实例。
    """
    return RecursiveSplitter(config)