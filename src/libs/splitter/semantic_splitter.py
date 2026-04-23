"""语义分割器 - 未来语义感知分割的占位符。"""

from typing import Any

from src.core.settings import Settings
from src.ingestion.models import Chunk, Document
from src.libs.splitter.base_splitter import BaseSplitter, SplitResult


class SemanticSplitter(BaseSplitter):
    """语义感知的文档分割器。

    使用 LLM 识别语义边界的未来实现占位符。
    """

    def split_document(self, document: Document, trace: Any | None = None) -> SplitResult:
        """语义分割 Document。

        注意：这是一个占位符。完整实现将使用
        LLM 来识别语义边界。

        Raises:
            NotImplementedError: 总是抛出 - 实现待定。
        """
        raise NotImplementedError(
            "SemanticSplitter 尚未实现。"
            "请改用 'recursive' 或 'fixed' 分割器。"
        )


def create_splitter(settings: Settings | None = None) -> BaseSplitter:
    """创建语义分割器实例。"""
    return SemanticSplitter()