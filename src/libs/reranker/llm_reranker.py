"""LLM 重排序器实现。"""

from pathlib import Path
from typing import Any

from src.core.settings import RerankConfig
from src.libs.llm.base_llm import BaseLLM
from src.libs.reranker.base_reranker import BaseReranker, RerankResult


class LLMReranker(BaseReranker):
    """基于 LLM 的重排序器。

    使用 LLM 对候选文档进行评分和重新排序。
    """

    DEFAULT_PROMPT_PATH = "config/prompts/rerank.txt"

    def __init__(self, config: RerankConfig, llm: BaseLLM | None = None):
        """初始化 LLM 重排序器。

        Args:
            config: 包含模型设置的 RerankConfig。
            llm: 可选的重排序用 LLM 实例。
        """
        self.config = config
        self.llm = llm
        self._prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        """从文件加载重排序提示模板。"""
        prompt_path = Path(self.DEFAULT_PROMPT_PATH)
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        # 如果文件不存在则使用默认提示
        return "Rank the following documents by relevance to the query.\nQuery: {query}\nDocuments: {documents}\nRanked IDs:"

    def rerank(
        self,
        query: str,
        candidate_ids: list[str],
        candidate_texts: list[str] | None = None,
        trace: Any | None = None,
    ) -> RerankResult:
        """使用 LLM 对候选文档进行重排序。

        Args:
            query: 搜索查询。
            candidate_ids: 候选 ID 列表。
            candidate_texts: 可选的候选文本。
            trace: 可选的追踪上下文。

        Returns:
            包含重排序 ID 和分数的 RerankResult。

        Raises:
            ValueError: 如果输入格式无效。
            RuntimeError: 如果重排序失败。
        """
        self._validate_inputs(query, candidate_ids, candidate_texts)

        if not candidate_ids:
            return RerankResult(reranked_ids=[], metadata={"reranker": "llm"})

        # 使用文档构建提示
        if candidate_texts:
            docs_text = "\n".join(
                f"{i}. [{id}] {text[:200]}"
                for i, (id, text) in enumerate(zip(candidate_ids, candidate_texts))
            )
        else:
            docs_text = "\n".join(f"{i}. [{id}]" for i, id in enumerate(candidate_ids))

        prompt = self._prompt_template.format(query=query, documents=docs_text)

        # 如果没有提供 LLM，返回原始顺序
        if self.llm is None:
            return RerankResult(
                reranked_ids=candidate_ids,
                scores=[1.0] * len(candidate_ids),
                metadata={"reranker": "llm", "llm_available": False},
            )

        # 调用 LLM
        try:
            response = self.llm.chat([{"role": "user", "content": prompt}])
            content = response.content

            # 解析 LLM 响应以获取排序后的 ID
            # 这是一个简化的解析器 - 生产环境中需要更健壮的解析
            ranked_ids = self._parse_llm_response(content, candidate_ids)

            return RerankResult(
                reranked_ids=ranked_ids,
                scores=[1.0] * len(ranked_ids),  # LLM 不提供分数
                metadata={"reranker": "llm", "llm_available": True},
            )

        except Exception as e:
            raise RuntimeError(f"LLM 重排序器失败: {e}") from e

    def _parse_llm_response(self, content: str, candidate_ids: list[str]) -> list[str]:
        """解析 LLM 响应以提取排序后的 ID。"""
        # 简单解析 - 在响应中查找 ID
        ranked = []
        for id in candidate_ids:
            if id in content:
                ranked.append(id)
        # 如果解析失败，返回原始顺序
        return ranked if ranked else candidate_ids


def create_reranker(config: RerankConfig) -> BaseReranker:
    """创建 LLM 重排序器实例。"""
    return LLMReranker(config)