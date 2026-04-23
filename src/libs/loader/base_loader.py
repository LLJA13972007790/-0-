"""文档加载器的基础抽象类。

此模块定义了所有文档加载器必须实现的抽象基类，
以确保不同加载器实现之间的接口一致性。
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
from pathlib import Path

from src.ingestion.models import Document


class BaseLoader(ABC):
    """文档加载器的抽象基类。

    所有文档加载器必须继承自此类并实现 `load` 方法。
    加载器负责解析文档并提取文本内容和元数据。

    Attributes:
        supported_extensions: 此加载器处理的文件扩展名列表。
    """

    supported_extensions: List[str] = []

    def __init__(self):
        """初始化加载器。"""
        pass

    @abstractmethod
    def load(self, path: str) -> Document:
        """从给定路径加载文档。

        Args:
            path: 文档文件的路径。

        Returns:
            包含文本内容和元数据的 Document 对象。

        Raises:
            FileNotFoundError: 如果文件不存在。
            ValueError: 如果文件格式不支持。
            IOError: 如果读取文件时出错。
        """
        pass

    def can_load(self, path: str) -> bool:
        """检查此加载器是否可以处理给定文件。

        Args:
            path: 文档文件的路径。

        Returns:
            如果此加载器支持文件扩展名则返回 True，否则返回 False。
        """
        ext = Path(path).suffix.lower()
        return ext in self.supported_extensions

    def get_metadata(self, path: str) -> Dict[str, Any]:
        """从文件路径提取基本元数据。

        这是一个便捷方法，从文件路径提取常见的元数据字段。
        加载器可以重写此方法以添加更具体的元数据。

        Args:
            path: 文档文件的路径。

        Returns:
            包含基本元数据的字典，包括 source_path。
        """
        file_path = Path(path)
        return {
            "source_path": str(file_path.absolute()),
            "filename": file_path.name,
            "file_extension": file_path.suffix.lower(),
        }

    def validate_path(self, path: str) -> None:
        """验证文件路径存在且可读。

        Args:
            path: 文档文件的路径。

        Raises:
            FileNotFoundError: 如果文件不存在。
            IOError: 如果文件不可读。
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件未找到: {path}")
        if not file_path.is_file():
            raise IOError(f"不是文件: {path}")