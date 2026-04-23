"""用于向块添加元数据的元数据富化转换。

此模块实现基于规则的元数据富化（标题、摘要、标签）
和可选的 LLM 增强及回退处理。
"""

import re
from typing import Optional, List, Dict, Any
import logging

from src.ingestion.models import Chunk
from src.ingestion.transform.base_transform import BaseTransform, TransformConfig


logger = logging.getLogger(__name__)


# 默认标题模式（第一行、标题等）
TITLE_PATTERNS = [
    r"^#\s+(.+)$",  # Markdown H1
    r"^(.+)\n[-=]+$",  # 带下划线的标题
    r"^([^\n]+)\n",  # 第一行
]

# 默认摘要长度
DEFAULT_SUMMARY_LENGTH = 200

# 用于标签提取的常见停用词
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "should", "could", "may", "might", "must", "can", "this",
    "that", "these", "those", "it", "its", "they", "them", "their"
}


class MetadataEnricher(BaseTransform):
    """用标题、摘要和标签富化块元数据的转换。

    富化器应用：
    1. 基于规则的元数据提取（标题、摘要、标签）
    2. 可选的 LLM 增强以获得更好的元数据

    Attributes:
        config: 转换配置。
        summary_length: 生成的摘要的目标长度。
    """

    def __init__(
        self,
        config: Optional[TransformConfig] = None,
        summary_length: int = DEFAULT_SUMMARY_LENGTH,
        llm_client: Optional[Any] = None
    ):
        """初始化 MetadataEnricher。

        Args:
            config: 可选的 TransformConfig。
            summary_length: 生成的摘要的目标长度。
            llm_client: 可选的 LLM 客户端用于富化。
        """
        super().__init__(
            enabled=config.enabled if config else True,
            use_llm=config.use_llm if config else False
        )
        self.config = config or TransformConfig()
        self.summary_length = summary_length
        self.llm_client = llm_client

    def transform(self, chunk: Chunk) -> Chunk:
        """通过富化其元数据来转换块。

        优先级策略：LLM 优先，失败 fallback 到规则模式。
        - 若 use_llm=True 且 llm_client 可用，先尝试 LLM 富化
        - 若 LLM 成功，直接使用 LLM 结果（不再调用规则，避免重复）
        - 若 LLM 失败/不可用，回退到规则富化

        Args:
            chunk: 要转换的块。

        Returns:
            带有富化元数据的转换后块。
        """
        if not self.enabled:
            return chunk

        # 创建副本以避免修改原始块
        enriched_chunk = Chunk(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata.copy(),
            start_offset=chunk.start_offset,
            end_offset=chunk.end_offset
        )

        # 优先尝试 LLM 富化（仅当启用 LLM 且客户端可用时）
        if self.use_llm and self.llm_client:
            llm_enriched = self._apply_llm_enrichment(enriched_chunk)
            # LLM 成功（未触发 fallback），直接返回
            if not llm_enriched.metadata.get("transform_fallback"):
                return llm_enriched
            # LLM 失败，继续使用规则模式（enriched_chunk 已在 _apply_llm_enrichment 中处理）
            enriched_chunk = llm_enriched

        # Fallback：应用基于规则的富化
        enriched_chunk = self._apply_rule_enrichment(enriched_chunk)

        return enriched_chunk

    def _apply_rule_enrichment(self, chunk: Chunk) -> Chunk:
        """应用基于规则的元数据富化。

        Args:
            chunk: 要富化的块。

        Returns:
            带有基于规则的元数据的块。
        """
        metadata = chunk.metadata

        # 提取标题
        if "title" not in metadata or not metadata["title"]:
            title = self._extract_title(chunk.text)
            metadata["title"] = title

        # 生成摘要
        if "summary" not in metadata or not metadata["summary"]:
            summary = self._generate_summary(chunk.text)
            metadata["summary"] = summary

        # 提取标签
        if "tags" not in metadata or not metadata["tags"]:
            tags = self._extract_tags(chunk.text)
            metadata["tags"] = tags

        metadata["enriched"] = True

        # 方案C：也将规则富化的元数据注入到 text 前面
        # 这样保持与 LLM 富化一致的行为
        if not chunk.metadata.get("enrichment_injected"):
            enriched_metadata = {
                "title": metadata["title"],
                "summary": metadata["summary"],
                "tags": metadata["tags"]
            }
            chunk = self._inject_enrichment_into_text(chunk, enriched_metadata)

        return chunk

    def _extract_title(self, text: str) -> str:
        """使用基于规则的模式从文本中提取标题。

        Args:
            text: 要提取标题的文本。

        Returns:
            提取的标题或生成的回退。
        """
        lines = text.strip().split("\n")

        for pattern in TITLE_PATTERNS:
            match = re.match(pattern, lines[0], re.MULTILINE)
            if match:
                title = match.group(1).strip()
                if title and len(title) > 3:
                    return title[:100]  # 限制标题长度

        # 回退：使用前几个词作为标题
        first_sentence = lines[0][:100]
        return first_sentence if first_sentence else "Untitled"

    def _generate_summary(self, text: str) -> str:
        """从文本生成摘要。

        Args:
            text: 要摘要的文本。

        Returns:
            生成的摘要。
        """
        # 取第一句直到 summary_length
        sentences = re.split(r"[.!?]+", text)
        summary_parts = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) + 1 <= self.summary_length:
                summary_parts.append(sentence)
                current_length += len(sentence) + 1
            else:
                # 如果第一句太长，截断它
                if not summary_parts:
                    return sentence[:self.summary_length] + "..."
                break

        summary = ". ".join(summary_parts)
        if not summary.endswith("."):
            summary += "."

        return summary if summary else "No summary available."

    def _extract_tags(self, text: str) -> List[str]:
        """基于词频从文本中提取标签。

        Args:
            text: 要提取标签的文本。

        Returns:
            提取的标签列表。
        """
        # 提取词
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

        # 统计词频
        word_freq = {}
        for word in words:
            if word not in STOPWORDS:
                word_freq[word] = word_freq.get(word, 0) + 1

        # 获取高频词作为标签
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        tags = [word for word, _ in sorted_words[:5]]

        return tags if tags else ["untagged"]

    def _apply_llm_enrichment(self, chunk: Chunk) -> Chunk:
        """应用基于 LLM 的元数据富化并在失败时回退。

        Args:
            chunk: 要富化的块。

        Returns:
            LLM 富化后的块，或在 LLM 失败时的回退结果。
        """
        try:
            prompt = self._build_enrichment_prompt(chunk)
            response = self.llm_client.generate(prompt)

            if response and response.strip():
                enriched_metadata = self._parse_llm_response(response)
                if enriched_metadata:
                    chunk.metadata.update(enriched_metadata)
                    chunk.metadata["llm_enriched"] = True
                    self._log_transform(chunk.id, "llm_enrich")

                    # 方案C：将 title/summary/tags 注入到 text 前面
                    # 这样 embedding 会包含语义增强信息，同时 metadata 也有结构化字段便于展示
                    chunk = self._inject_enrichment_into_text(chunk, enriched_metadata)

                    return chunk

            return self._create_fallback_result(chunk, "llm_empty_response", transform_name="metadata_enricher")

        except Exception as e:
            logger.warning(f"LLM 富化失败 for chunk {chunk.id}: {e}")
            return self._create_fallback_result(chunk, f"llm_error:{str(e)}", transform_name="metadata_enricher")

    def _inject_enrichment_into_text(self, chunk: Chunk, enriched_metadata: Dict[str, Any]) -> Chunk:
        """将富化的元数据注入到 chunk.text 前面。

        采用方案C：Text + Metadata 双写
        - 追加到 text：保证能被 embedding 覆盖，可被检索
        - 同时存到 metadata：便于后续展示（如搜索结果展示标题）

        Args:
            chunk: 要注入的块。
            enriched_metadata: 富化的元数据字典。

        Returns:
            注入后的块。
        """
        title = enriched_metadata.get("title", "")
        summary = enriched_metadata.get("summary", "")
        tags = enriched_metadata.get("tags", [])

        # 构建注入文本
        injection_parts = []
        if title:
            injection_parts.append(f"[TITLE: {title}]")
        if summary:
            injection_parts.append(f"[SUMMARY: {summary}]")
        if tags:
            tags_str = ", ".join(tags) if isinstance(tags, list) else str(tags)
            injection_parts.append(f"[TAGS: {tags_str}]")

        if injection_parts:
            injection_text = "\n".join(injection_parts) + "\n\n"
            chunk.text = injection_text + chunk.text
            chunk.metadata["enrichment_injected"] = True

        return chunk

    def _build_enrichment_prompt(self, chunk: Chunk) -> str:
        """为 LLM 元数据富化构建提示。

        Args:
            chunk: 要构建提示的块。

        Returns:
            格式化后的提示字符串。
        """
        return f"""Analyze the following text and provide metadata enrichment.
Extract a title, a brief summary (max 200 characters), and 3-5 tags.
Return in the format:
TITLE: <title>
SUMMARY: <summary>
TAGS: <tag1>, <tag2>, <tag3>

Text:
{chunk.text[:500]}

Output:"""

    def _parse_llm_response(self, response: str) -> Optional[Dict[str, Any]]:
        """解析 LLM 响应以提取元数据。

        Args:
            response: LLM 响应文本。

        Returns:
            包含提取的元数据的字典或 None。
        """
        metadata = {}

        # 解析标题
        title_match = re.search(r"TITLE:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        if title_match:
            metadata["title"] = title_match.group(1).strip()[:100]

        # 解析摘要
        summary_match = re.search(r"SUMMARY:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        if summary_match:
            metadata["summary"] = summary_match.group(1).strip()[:200]

        # 解析标签
        tags_match = re.search(r"TAGS:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        if tags_match:
            tags_str = tags_match.group(1).strip()
            metadata["tags"] = [t.strip() for t in tags_str.split(",")[:5]]

        return metadata if metadata else None


class MetadataEnricherFactory:
    """用于创建 MetadataEnricher 实例的工厂类。"""

    @staticmethod
    def create(
        use_llm: bool = False,
        llm_client: Optional[Any] = None,
        summary_length: int = DEFAULT_SUMMARY_LENGTH
    ) -> MetadataEnricher:
        """创建 MetadataEnricher 实例。

        Args:
            use_llm: 是否使用 LLM 富化。
            llm_client: 可选的 LLM 客户端实例。
            summary_length: 目标摘要长度。

        Returns:
            配置好的 MetadataEnricher 实例。
        """
        config = TransformConfig(
            enabled=True,
            use_llm=use_llm
        )

        return MetadataEnricher(
            config=config,
            summary_length=summary_length,
            llm_client=llm_client
        )