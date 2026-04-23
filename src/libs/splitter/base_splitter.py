"""Modular RAG MCP Server 的基础 Splitter 接口。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.ingestion.models import Chunk


@dataclass
class SplitResult:
    """文档分割操作的结果。"""

    chunks: list[Chunk]
    metadata: dict[str, Any] | None = None


class BaseSplitter(ABC):
    """文档分割器的抽象基类。

    所有分割器实现必须继承自此类并实现 split_document() 方法。
    这确保了可插拔的架构，可以通过配置切换不同的分割策略。
    """

    @abstractmethod
    def split_document(
        self, document: "Document", trace: Any | None = None
    ) -> SplitResult:
        """将 Document 分割成 Chunks。

        Args:
            document: 包含文本和元数据的 Document 实例。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含 Chunk 列表和可选元数据的 SplitResult。

        Raises:
            ValueError: 如果文档格式无效。
            RuntimeError: 如果分割操作失败。
        """
        ...

    def split_text(
        self, text: str, trace: Any | None = None
    ) -> SplitResult:
        """将文本字符串分割成 Chunks（向后兼容）。

        此方法将文本包装在最小 Document 中，并委托给 split_document()。
        实现应优先使用 split_document() 以获得完整的偏移量跟踪。

        Args:
            text: 要分割的文本字符串。
            trace: 可选的追踪上下文，用于可观测性。

        Returns:
            包含 Chunk 列表的 SplitResult。

        Raises:
            ValueError: 如果文本格式无效。
        """
        from src.ingestion.models import Document

        self._validate_input(text)
        document = Document(id="", text=text, metadata={})
        return self.split_document(document, trace)

    def _validate_input(self, text: str) -> None:
        """验证输入文本。

        Args:
            text: 要验证的文本字符串。

        Raises:
            ValueError: 如果文本无效。
        """
        if not isinstance(text, str):
            raise ValueError(
                f"text 必须是字符串, 收到 {type(text).__name__}"
            )
        if not text:
            raise ValueError("text 不能为空")


# 类型提示的前向引用
from src.ingestion.models import Document