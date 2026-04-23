"""使用模拟LLM的LLM Reranker单元测试。

测试LLM Reranker正确处理带LLM反馈的重排序。
"""

import pytest
from unittest.mock import patch, MagicMock, Mock
import tempfile
from pathlib import Path

from src.core.settings import RerankConfig
from src.libs.llm.base_llm import BaseLLM, LLMResponse
from src.libs.reranker.base_reranker import RerankResult
from src.libs.reranker.llm_reranker import LLMReranker, create_reranker
from src.libs.reranker.reranker_factory import RerankerFactory


@pytest.fixture
def mock_llm():
    """创建一个模拟LLM。"""
    mock = MagicMock(spec=BaseLLM)
    return mock


@pytest.fixture
def reranker(mock_llm):
    """使用模拟LLM创建LLMReranker。"""
    config = RerankConfig(provider="llm", model="gpt-4")
    return LLMReranker(config, llm=mock_llm)


@pytest.fixture
def reranker_no_llm():
    """创建没有LLM的LLMReranker（回退模式）。"""
    config = RerankConfig(provider="llm", model="gpt-4")
    return LLMReranker(config, llm=None)


class TestLLMReranker:
    """LLM Reranker实现测试。"""

    def test_rerank_validates_inputs(self, reranker):
        """rerank()应验证输入格式。"""
        # 空查询应抛出
        with pytest.raises(ValueError, match="不能为空"):
            reranker.rerank(query="", candidate_ids=["doc1", "doc2"])

        # 非列表candidate_ids应抛出
        with pytest.raises(ValueError, match="必须是列表"):
            reranker.rerank(query="test", candidate_ids="不是列表")

    def test_rerank_with_no_candidates(self, reranker):
        """rerank()应处理空候选列表。"""
        result = reranker.rerank(query="test query", candidate_ids=[])

        assert isinstance(result, RerankResult)
        assert result.reranked_ids == []

    def test_rerank_returns_original_order_without_llm(self, reranker_no_llm):
        """没有LLM时rerank()应返回原始顺序。"""
        candidate_ids = ["doc1", "doc2", "doc3"]
        candidate_texts = ["文本1", "文本2", "文本3"]

        result = reranker_no_llm.rerank(
            query="test query",
            candidate_ids=candidate_ids,
            candidate_texts=candidate_texts,
        )

        assert result.reranked_ids == candidate_ids
        assert result.scores == [1.0, 1.0, 1.0]
        assert result.metadata["llm_available"] is False

    def test_rerank_with_llm_mock_response(self, reranker, mock_llm):
        """rerank()应调用LLM并解析响应。"""
        mock_llm.chat.return_value = LLMResponse(content="排序: doc2, doc1, doc3")

        result = reranker.rerank(
            query="test query",
            candidate_ids=["doc1", "doc2", "doc3"],
            candidate_texts=["文本1", "文本2", "文本3"],
        )

        # 应已调用LLM
        mock_llm.chat.assert_called_once()
        call_args = mock_llm.chat.call_args[0][0]
        assert len(call_args) == 1
        assert call_args[0]["role"] == "user"

        # 应返回解析的结果
        assert isinstance(result, RerankResult)
        assert result.metadata["llm_available"] is True

    def test_rerank_parses_llm_response(self, reranker, mock_llm):
        """rerank()应解析LLM响应以提取排序的ID。"""
        # LLM返回包含文档ID的内容
        mock_llm.chat.return_value = LLMResponse(
            content="基于相关性: doc2最相关，其次是doc3，然后是doc1。最终排序: doc2, doc3, doc1"
        )

        result = reranker.rerank(
            query="test query",
            candidate_ids=["doc1", "doc2", "doc3"],
            candidate_texts=["文本1", "文本2", "文本3"],
        )

        # 解析器应提取出现在响应中的ID
        assert isinstance(result, RerankResult)
        # 所有原始ID应在结果中
        for id in ["doc1", "doc2", "doc3"]:
            assert id in result.reranked_ids

    def test_rerank_llm_failure_raises_error(self, reranker, mock_llm):
        """如果LLM失败，rerank()应抛出RuntimeError。"""
        mock_llm.chat.side_effect = RuntimeError("LLM不可用")

        with pytest.raises(RuntimeError) as exc_info:
            reranker.rerank(
                query="test query",
                candidate_ids=["doc1", "doc2"],
                candidate_texts=["文本1", "文本2"],
            )

        assert "LLM" in str(exc_info.value)

    def test_rerank_without_candidate_texts(self, reranker, mock_llm):
        """rerank()应处理没有候选文本的情况。"""
        mock_llm.chat.return_value = LLMResponse(content="doc1, doc2")

        result = reranker.rerank(
            query="test query",
            candidate_ids=["doc1", "doc2"],
            candidate_texts=None,
        )

        # 仍应工作
        mock_llm.chat.assert_called_once()

    def test_rerank_includes_query_in_prompt(self, reranker, mock_llm):
        """rerank()应在发送给LLM的提示中包含查询。"""
        captured_prompt = {}

        def capture_chat(messages):
            captured_prompt["content"] = messages[0]["content"]
            return LLMResponse(content="doc1, doc2")

        mock_llm.chat.side_effect = capture_chat

        reranker.rerank(
            query="什么是机器学习？",
            candidate_ids=["doc1", "doc2"],
            candidate_texts=["ML介绍", "深度学习介绍"],
        )

        # 查询应在提示中
        assert "什么是机器学习？" in captured_prompt["content"]


class TestLLMRerankerPromptLoading:
    """测试LLM Reranker的提示加载。"""

    def test_loads_custom_prompt_file(self, mock_llm):
        """如果文件存在，rerank()应从文件加载提示。"""
        # 创建临时提示文件
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("自定义提示: 排序 {query} 与文档 {documents}")
            temp_path = f.name

        try:
            config = RerankConfig(provider="llm", model="gpt-4")
            reranker = LLMReranker(config, llm=mock_llm)
            # 覆盖提示路径
            reranker.DEFAULT_PROMPT_PATH = temp_path
            reranker._prompt_template = reranker._load_prompt()

            assert reranker._prompt_template == "自定义提示: 排序 {query} 与文档 {documents}"
        finally:
            Path(temp_path).unlink()

    def test_uses_default_prompt_if_file_not_found(self, mock_llm):
        """如果文件不存在，rerank()应使用默认提示。"""
        config = RerankConfig(provider="llm", model="gpt-4")
        reranker = LLMReranker(config, llm=mock_llm)
        reranker.DEFAULT_PROMPT_PATH = "/nonexistent/prompt.txt"
        prompt = reranker._load_prompt()

        # 应返回默认提示
        assert "Rank" in prompt
        assert "{query}" in prompt


class TestLLMRerankerFactory:
    """测试LLM的RerankerFactory路由。"""

    def test_factory_routes_to_llm(self):
        """当提供商是'llm'时，工厂应路由到LLM Reranker。"""
        config = RerankConfig(provider="llm", model="gpt-4")

        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.create_reranker.return_value = MagicMock()
            mock_import.return_value = mock_module

            result = RerankerFactory.create(config)

            mock_module.create_reranker.assert_called_once_with(config)

    def test_factory_raises_for_unknown_provider(self):
        """对于未知提供商，工厂应抛出ValueError。"""
        config = RerankConfig(provider="unknown", model="gpt-4")

        with pytest.raises(ValueError) as exc_info:
            RerankerFactory.create(config)

        error_msg = str(exc_info.value)
        assert "unknown" in error_msg.lower()


class TestCreateLLMReranker:
    """测试create_reranker工厂函数。"""

    def test_create_llm_reranker(self):
        """create_reranker应创建LLMReranker实例。"""
        config = RerankConfig(provider="llm", model="gpt-4")
        reranker = create_reranker(config)
        assert isinstance(reranker, LLMReranker)

    def test_create_llm_reranker_with_llm(self, mock_llm):
        """create_reranker应使用提供的LLM创建LLMReranker。"""
        config = RerankConfig(provider="llm", model="gpt-4")
        reranker = LLMReranker(config, llm=mock_llm)

        assert reranker.llm is mock_llm


class TestLLMRerankerOutput:
    """测试LLM Reranker输出结构。"""

    def test_rerank_returns_structured_output(self, mock_llm):
        """rerank()应返回结构化的RerankResult。"""
        mock_llm.chat.return_value = LLMResponse(content="doc1, doc2")

        config = RerankConfig(provider="llm", model="gpt-4")
        reranker = LLMReranker(config, llm=mock_llm)

        result = reranker.rerank(
            query="test",
            candidate_ids=["doc1", "doc2"],
            candidate_texts=["文本1", "文本2"],
        )

        # 应有reranked_ids
        assert isinstance(result.reranked_ids, list)
        # 应有分数（即使是一致的）
        assert isinstance(result.scores, list)
        # 应有元数据
        assert isinstance(result.metadata, dict)

    def test_rerank_scores_are_valid(self, reranker_no_llm):
        """没有LLM时rerank()应返回有效分数。"""
        result = reranker_no_llm.rerank(
            query="test",
            candidate_ids=["doc1", "doc2", "doc3"],
            candidate_texts=["文本1", "文本2", "文本3"],
        )

        # 当LLM不可用时，所有分数应为1.0
        assert all(s == 1.0 for s in result.scores)
        assert len(result.scores) == 3