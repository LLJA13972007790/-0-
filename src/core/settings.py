"""Configuration loading and validation for Modular RAG MCP Server."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    """LLM provider configuration."""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0


@dataclass
class EmbeddingConfig:
    """Embedding provider configuration."""

    provider: str = "openai"
    model: str = "text-embedding-3-small"
    api_key: str | None = None
    batch_size: int = 100


@dataclass
class VectorStoreConfig:
    """Vector store configuration."""

    provider: str = "chroma"
    persist_directory: str = "data/db/chroma"
    collection_name: str = "default"


@dataclass
class RetrievalConfig:
    """Retrieval pipeline configuration."""

    top_k: int = 10
    hybrid_alpha: float = 0.5


@dataclass
class RerankConfig:
    """Reranker configuration."""

    enabled: bool = False
    provider: str = "none"
    model: str | None = None


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""

    enabled: bool = False
    provider: str = "ragas"


@dataclass
class ObservabilityConfig:
    """Observability configuration."""

    log_level: str = "INFO"
    trace_file: str = "logs/traces.jsonl"
    app_log_file: str = "logs/app.log"


@dataclass
class Settings:
    """Root settings container for the application."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)


def _resolve_env_vars(value: Any) -> Any:
    """Resolve environment variable references in config values.

    Supports ${ENV_VAR} syntax.
    """
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        env_var = value[2:-1]
        return Path.cwd()  # placeholder - actual env resolution done at usage
    return value


def _parse_yaml_raw(raw: dict[str, Any], section: str) -> dict[str, Any]:
    """Parse a raw YAML section into typed config."""
    return raw.get(section, {})


def _check_required_fields(
    section_raw: dict[str, Any], section_name: str, required_fields: list[str]
) -> None:
    """Check that required fields are present in a YAML section.

    Args:
        section_raw: The parsed YAML section dict.
        section_name: Name of the section (e.g. "llm", "embedding") for error messages.
        required_fields: List of required field names.

    Raises:
        ValueError: If any required field is missing, listing all missing fields.
    """
    missing = [f"{section_name}.{field}" for field in required_fields if field not in section_raw]
    if missing:
        raise ValueError(
            f"Settings validation failed (missing required fields):\n  - " +
            "\n  - ".join(missing)
        )


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """Load settings from a YAML configuration file.

    Args:
        path: Path to the settings YAML file.

    Returns:
        Settings instance with all configuration loaded.

    Raises:
        FileNotFoundError: If the settings file does not exist.
        ValueError: If a required field is missing.
    """
    settings_path = Path(path)
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")

    with open(settings_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not raw:
        raw = {}

    # Build LLM config
    llm_raw = _parse_yaml_raw(raw, "llm")
    _check_required_fields(llm_raw, "llm", ["provider", "model"])
    llm = LLMConfig(
        provider=llm_raw["provider"],
        model=llm_raw["model"],
        api_key=llm_raw.get("api_key"),
        base_url=llm_raw.get("base_url"),
        temperature=llm_raw.get("temperature", 0.0),
    )

    # Build Embedding config
    emb_raw = _parse_yaml_raw(raw, "embedding")
    _check_required_fields(emb_raw, "embedding", ["provider", "model"])
    embedding = EmbeddingConfig(
        provider=emb_raw["provider"],
        model=emb_raw["model"],
        api_key=emb_raw.get("api_key"),
        batch_size=emb_raw.get("batch_size", 100),
    )

    # Build VectorStore config
    vs_raw = _parse_yaml_raw(raw, "vector_store")
    _check_required_fields(vs_raw, "vector_store", ["provider", "collection_name"])
    vector_store = VectorStoreConfig(
        provider=vs_raw["provider"],
        persist_directory=vs_raw.get("persist_directory", "data/db/chroma"),
        collection_name=vs_raw["collection_name"],
    )

    # Build Retrieval config
    ret_raw = _parse_yaml_raw(raw, "retrieval")
    retrieval = RetrievalConfig(
        top_k=ret_raw.get("top_k", 10),
        hybrid_alpha=ret_raw.get("hybrid_alpha", 0.5),
    )

    # Build Rerank config
    rerank_raw = _parse_yaml_raw(raw, "rerank")
    rerank = RerankConfig(
        enabled=rerank_raw.get("enabled", False),
        provider=rerank_raw.get("provider", "none"),
        model=rerank_raw.get("model"),
    )

    # Build Evaluation config
    eval_raw = _parse_yaml_raw(raw, "evaluation")
    evaluation = EvaluationConfig(
        enabled=eval_raw.get("enabled", False),
        provider=eval_raw.get("provider", "ragas"),
    )

    # Build Observability config
    obs_raw = _parse_yaml_raw(raw, "observability")
    observability = ObservabilityConfig(
        log_level=obs_raw.get("log_level", "INFO"),
        trace_file=obs_raw.get("trace_file", "logs/traces.jsonl"),
        app_log_file=obs_raw.get("app_log_file", "logs/app.log"),
    )

    settings = Settings(
        llm=llm,
        embedding=embedding,
        vector_store=vector_store,
        retrieval=retrieval,
        rerank=rerank,
        evaluation=evaluation,
        observability=observability,
    )

    validate_settings(settings)
    return settings


def validate_settings(settings: Settings) -> None:
    """Validate that all required fields are present and well-formed.

    Args:
        settings: The Settings instance to validate.

    Raises:
        ValueError: If a required field is missing or invalid.
    """
    errors: list[str] = []

    # LLM validation
    if not settings.llm.model:
        errors.append("llm.model is required")

    # Embedding validation
    if not settings.embedding.model:
        errors.append("embedding.model is required")

    # VectorStore validation
    if not settings.vector_store.collection_name:
        errors.append("vector_store.collection_name is required")

    # Retrieval validation
    if settings.retrieval.top_k < 1:
        errors.append("retrieval.top_k must be >= 1")
    if not 0.0 <= settings.retrieval.hybrid_alpha <= 1.0:
        errors.append("retrieval.hybrid_alpha must be between 0.0 and 1.0")

    # Rerank validation
    valid_rerank_providers = {"none", "cross-encoder", "llm"}
    if settings.rerank.provider not in valid_rerank_providers:
        errors.append(
            f"rerank.provider must be one of {valid_rerank_providers}, "
            f"got '{settings.rerank.provider}'"
        )

    # Observability validation
    valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    if settings.observability.log_level not in valid_log_levels:
        errors.append(
            f"observability.log_level must be one of {valid_log_levels}, "
            f"got '{settings.observability.log_level}'"
        )

    if errors:
        raise ValueError(
            f"Settings validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )