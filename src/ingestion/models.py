"""摄入和检索的核心数据模型。

此模块定义了贯穿摄入管道和检索系统的基础数据结构。
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
import hashlib


@dataclass
class Document:
    """表示知识库中的文档。

    Attributes:
        id: 文档的唯一标识符（由 PDF hash 生成，确保幂等性）。
        text: 完整文档文本内容（Markdown 格式）。
        metadata: 关于文档的附加元数据。

    Metadata 标准字段：
        - source_path (str): 原始文件路径
        - doc_type (str): 文档类型，如 "pdf", "markdown"
        - pdf_hash (str): PDF 文件的 SHA256 哈希值
        - page_count (int): PDF 总页数
        - title (str): 文档标题（如果能提取）
        - author (str): 文档作者（如果能提取）
        - images (List[Dict]): 图片引用列表，每项包含：
            - index (int): 全局序号
            - page (int): 所在页码
            - image_index_on_page (int): 该页第几张
            - filename (str): 文件名
            - path (str): 绝对路径
            - relative_path (str): 相对于 extracted_images 根目录的路径
            - width (int): 图片宽度
            - height (int): 图片高度
            - ext (str): 扩展名
            - md_ref (str): Markdown 图片引用，如 "![alt](filename)"
        - load_error (str): 错误类型（如有）
        - load_error_detail (str): 错误详情（如有）
        - load_failed_at (str): 失败阶段（如有）
    """
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """将文档转换为字典以进行序列化。"""
        return asdict(self)

    def to_json(self) -> str:
        """将文档转换为 JSON 字符串。"""
        import json
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """从字典创建文档。"""
        return cls(
            id=data["id"],
            text=data["text"],
            metadata=data.get("metadata", {})
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Document":
        """从 JSON 字符串创建文档。"""
        import json
        return cls.from_dict(json.loads(json_str))

    def generate_id(self) -> str:
        """从内容生成稳定的基于哈希的 ID。"""
        content_hash = hashlib.sha256(self.text.encode()).hexdigest()[:16]
        return f"doc_{content_hash}"


@dataclass
class Chunk:
    """表示文档的一个块。

    Attributes:
        id: 块的唯一标识符。
        text: 块的文本内容。
        metadata: 关于块的附加元数据。
        start_offset: 块在原始文档中开始的字符偏移量。
        end_offset: 块在原始文档中结束的字符偏移量。

    Metadata 标准字段：
        - source (str): 来源文件路径
        - chunk_index (int): 块在文档中的序号
        - images (List[Dict]): 块中包含的图片引用列表，每项包含：
            - image_id (str): 图片唯一标识
            - page (int): 所在页码
            - caption (str): 图片描述（由 Transform 阶段生成）
            - md_ref (str): Markdown 图片引用
        - title (str): 块级标题（如果适用）
        - summary (str): 块级摘要（由 Transform 阶段生成）
        - tags (List[str]): 主题标签（由 Transform 阶段生成）
        - enrichment_injected (bool): 是否已注入富化信息
    """
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    start_offset: int = 0
    end_offset: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """将块转换为字典以进行序列化。"""
        return asdict(self)

    def to_json(self) -> str:
        """将块转换为 JSON 字符串。"""
        import json
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """从字典创建块。"""
        return cls(
            id=data["id"],
            text=data["text"],
            metadata=data.get("metadata", {}),
            start_offset=data.get("start_offset", 0),
            end_offset=data.get("end_offset", 0)
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Chunk":
        """从 JSON 字符串创建块。"""
        import json
        return cls.from_dict(json.loads(json_str))

    def generate_id(self, source_path: Optional[str] = None) -> str:
        """从内容和源生成稳定的基于哈希的 ID。

        Args:
            source_path: 可选的源文件路径以包含在哈希中。

        Returns:
            确定的块 ID。
        """
        content = self.text
        if source_path:
            content = f"{source_path}:{content}"
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return f"chunk_{content_hash}"


@dataclass
class Record:
    """表示知识库中存储的记录。

    这是结合了块数据与计算向量和索引的最终存储形式。

    Attributes:
        chunk_id: 对原始块的引用。
        collection: 此记录所属的集合。
        dense_vector: 密集 embedding 向量。
        sparse_vector: 稀疏 BM25 向量（可选）。
        metadata: 扩展元数据，包括标题、标签、图片等信息。

    Metadata 标准字段：
        - source (str): 来源文件路径
        - chunk_index (int): 块在文档中的序号
        - title (str): 块级标题
        - summary (str): 块级摘要
        - tags (List[str]): 主题标签
        - images (List[Dict]): 图片引用列表
        - enrichment_injected (bool): 是否已注入富化信息
    """
    chunk_id: str
    collection: str
    dense_vector: Optional[List[float]] = None
    sparse_vector: Optional[Dict[str, float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """将记录转换为字典以进行序列化。"""
        return asdict(self)

    def to_json(self) -> str:
        """将记录转换为 JSON 字符串。"""
        import json
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Record":
        """从字典创建记录。"""
        return cls(
            chunk_id=data["chunk_id"],
            collection=data["collection"],
            dense_vector=data.get("dense_vector"),
            sparse_vector=data.get("sparse_vector"),
            metadata=data.get("metadata", {})
        )

    @classmethod
    def from_json(cls, json_str: str) -> "Record":
        """从 JSON 字符串创建记录。"""
        import json
        return cls.from_dict(json.loads(json_str))