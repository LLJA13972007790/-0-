"""Modular RAG MCP Server 的配置加载和验证。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    """LLM 提供者配置。"""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0


@dataclass
class EmbeddingConfig:
    """Embedding 提供者配置。"""

    provider: str = "openai"
    model: str = "text-embedding-3-small"
    api_key: str | None = None
    base_url: str | None = None
    batch_size: int = 100


@dataclass
class VectorStoreConfig:
    """向量存储配置。"""

    provider: str = "chroma"
    persist_directory: str = "data/db/chroma"
    collection_name: str = "default"


@dataclass
class RetrievalConfig:
    """检索管道配置。"""

    top_k: int = 10
    hybrid_alpha: float = 0.5


@dataclass
class RerankConfig:
    """重排序器配置。"""

    enabled: bool = False
    provider: str = "none"
    model: str | None = None


@dataclass
class EvaluationConfig:
    """评估配置。"""

    enabled: bool = False
    provider: str = "ragas"


@dataclass
class ObservabilityConfig:
    """可观测性配置。"""

    log_level: str = "INFO"
    trace_file: str = "logs/traces.jsonl"
    app_log_file: str = "logs/app.log"


@dataclass
class SplitterConfig:
    """分割器配置。"""

    provider: str = "recursive"
    chunk_size: int = 500
    chunk_overlap: int = 50


@dataclass
class Settings:
    """应用程序的根设置容器。"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    splitter: SplitterConfig = field(default_factory=SplitterConfig)


def _resolve_env_vars(value: Any) -> Any:
    """解析配置值中的环境变量引用。

    支持 ${ENV_VAR} 语法。
    """
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]
        return Path.cwd()  # 占位符 - 实际环境解析在使用时完成
    return value


def _parse_yaml_raw(raw: dict[str, Any], section: str) -> dict[str, Any]:
    """将原始 YAML 部分解析为类型化配置。"""
    return raw.get(section, {})


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """从 YAML 配置文件加载设置。

    Args:
        path: 设置 YAML 文件的路径。

    Returns:
        加载了所有配置的 Settings 实例。

    Raises:
        FileNotFoundError: 如果设置文件不存在。
    """
    settings_path = Path(path)
    if not settings_path.exists():
        raise FileNotFoundError(f"设置文件未找到: {settings_path}")

    with open(settings_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        raw = {}

    # 构建 LLM 配置
    llm_raw = _parse_yaml_raw(raw, "llm")
    llm = LLMConfig(
        provider=llm_raw.get("provider", ""),
        model=llm_raw.get("model", ""),
        api_key=llm_raw.get("api_key"),
        base_url=llm_raw.get("base_url"),
        temperature=llm_raw.get("temperature", 0.0),
    )

    # 构建 Embedding 配置
    emb_raw = _parse_yaml_raw(raw, "embedding")
    embedding = EmbeddingConfig(
        provider=emb_raw.get("provider", ""),
        model=emb_raw.get("model", ""),
        api_key=emb_raw.get("api_key"),
        base_url=emb_raw.get("base_url"),
        batch_size=emb_raw.get("batch_size", 100),
    )

    # 构建 VectorStore 配置
    vs_raw = _parse_yaml_raw(raw, "vector_store")
    vector_store = VectorStoreConfig(
        provider=vs_raw.get("provider", ""),
        persist_directory=vs_raw.get("persist_directory", "data/db/chroma"),
        collection_name=vs_raw.get("collection_name", ""),
    )

    # 构建 Retrieval 配置
    ret_raw = _parse_yaml_raw(raw, "retrieval")
    retrieval = RetrievalConfig(
        top_k=ret_raw.get("top_k", 10),
        hybrid_alpha=ret_raw.get("hybrid_alpha", 0.5),
    )

    # 构建 Rerank 配置
    rerank_raw = _parse_yaml_raw(raw, "rerank")
    rerank = RerankConfig(
        enabled=rerank_raw.get("enabled", False),
        provider=rerank_raw.get("provider", "none"),
        model=rerank_raw.get("model"),
    )

    # 构建 Evaluation 配置
    eval_raw = _parse_yaml_raw(raw, "evaluation")
    evaluation = EvaluationConfig(
        enabled=eval_raw.get("enabled", False),
        provider=eval_raw.get("provider", "ragas"),
    )

    # 构建 Observability 配置
    obs_raw = _parse_yaml_raw(raw, "observability")
    observability = ObservabilityConfig(
        log_level=obs_raw.get("log_level", "INFO"),
        trace_file=obs_raw.get("trace_file", "logs/traces.jsonl"),
        app_log_file=obs_raw.get("app_log_file", "logs/app.log"),
    )

    # 构建 Splitter 配置
    splitter_raw = _parse_yaml_raw(raw, "splitter")
    splitter = SplitterConfig(
        provider=splitter_raw.get("provider", "recursive"),
        chunk_size=splitter_raw.get("chunk_size", 500),
        chunk_overlap=splitter_raw.get("chunk_overlap", 50),
    )

    settings = Settings(
        llm=llm,
        embedding=embedding,
        vector_store=vector_store,
        retrieval=retrieval,
        rerank=rerank,
        evaluation=evaluation,
        observability=observability,
        splitter=splitter,
    )

    validate_settings(settings)
    return settings


def validate_settings(settings: Settings) -> None:
    """验证所有必需字段都存在且格式良好。

    Args:
        settings: 要验证的 Settings 实例。

    Raises:
        ValueError: 如果必需字段缺失或无效。
    """
    errors: list[str] = []

    # LLM 必需字段
    if not settings.llm.provider:
        errors.append("llm.provider 是必需的")
    if not settings.llm.model:
        errors.append("llm.model 是必需的")

    # Embedding 必需字段
    if not settings.embedding.provider:
        errors.append("embedding.provider 是必需的")
    if not settings.embedding.model:
        errors.append("embedding.model 是必需的")

    # VectorStore 必需字段
    if not settings.vector_store.provider:
        errors.append("vector_store.provider 是必需的")
    if not settings.vector_store.collection_name:
        errors.append("vector_store.collection_name 是必需的")

    # Retrieval 验证
    if settings.retrieval.top_k < 1:
        errors.append("retrieval.top_k 必须 >= 1")
    if not 0.0 <= settings.retrieval.hybrid_alpha <= 1.0:
        errors.append("retrieval.hybrid_alpha 必须在 0.0 和 1.0 之间")

    # Rerank 验证
    valid_rerank_providers = {"none", "cross-encoder", "llm"}
    if settings.rerank.provider not in valid_rerank_providers:
        errors.append(
            f"rerank.provider 必须是 {valid_rerank_providers} 之一, "
            f"收到 '{settings.rerank.provider}'"
        )

    # Observability 验证
    valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if settings.observability.log_level not in valid_log_levels:
        errors.append(
            f"observability.log_level 必须是 {valid_log_levels} 之一, "
            f"收到 '{settings.observability.log_level}'"
        )

    if errors:
        raise ValueError(
            f"设置验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
        )