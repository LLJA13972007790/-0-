"""Tests for configuration loading and validation."""

import pytest
import tempfile
from pathlib import Path

from src.core.settings import (
    Settings,
    load_settings,
    validate_settings,
    LLMConfig,
    EmbeddingConfig,
    VectorStoreConfig,
    RetrievalConfig,
    RerankConfig,
    EvaluationConfig,
    ObservabilityConfig,
)


class TestSettingsDataclasses:
    """Test that settings dataclasses initialize with correct defaults."""

    def test_llm_config_defaults(self) -> None:
        config = LLMConfig()
        assert config.provider == "openai"
        assert config.model == "gpt-4o-mini"
        assert config.temperature == 0.0

    def test_embedding_config_defaults(self) -> None:
        config = EmbeddingConfig()
        assert config.provider == "openai"
        assert config.model == "text-embedding-3-small"
        assert config.batch_size == 100

    def test_vector_store_config_defaults(self) -> None:
        config = VectorStoreConfig()
        assert config.provider == "chroma"
        assert config.collection_name == "default"

    def test_retrieval_config_defaults(self) -> None:
        config = RetrievalConfig()
        assert config.top_k == 10
        assert config.hybrid_alpha == 0.5

    def test_rerank_config_defaults(self) -> None:
        config = RerankConfig()
        assert config.enabled is False
        assert config.provider == "none"

    def test_evaluation_config_defaults(self) -> None:
        config = EvaluationConfig()
        assert config.enabled is False
        assert config.provider == "ragas"

    def test_observability_config_defaults(self) -> None:
        config = ObservabilityConfig()
        assert config.log_level == "INFO"
        assert config.trace_file == "logs/traces.jsonl"

    def test_root_settings_defaults(self) -> None:
        settings = Settings()
        assert settings.llm.provider == "openai"
        assert settings.vector_store.provider == "chroma"


class TestLoadSettings:
    """Test load_settings loads valid configuration files."""

    def test_load_valid_settings(self, tmp_path: Path) -> None:
        config_content = """
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.0

embedding:
  provider: openai
  model: text-embedding-3-small
  batch_size: 100

vector_store:
  provider: chroma
  persist_directory: data/db/chroma
  collection_name: default

retrieval:
  top_k: 10
  hybrid_alpha: 0.5

rerank:
  enabled: false
  provider: none

evaluation:
  enabled: false
  provider: ragas

observability:
  log_level: INFO
  trace_file: logs/traces.jsonl
  app_log_file: logs/app.log
"""
        settings_file = tmp_path / "settings.yaml"
        settings_file.write_text(config_content)

        settings = load_settings(settings_file)

        assert settings.llm.provider == "openai"
        assert settings.llm.model == "gpt-4o-mini"
        assert settings.embedding.provider == "openai"
        assert settings.vector_store.provider == "chroma"
        assert settings.retrieval.top_k == 10
        assert settings.rerank.provider == "none"
        assert settings.observability.log_level == "INFO"

    def test_load_missing_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_settings("nonexistent/path/settings.yaml")

    def test_load_missing_llm_provider_raises_with_field_path(self, tmp_path: Path) -> None:
        config_content = """
llm:
  model: gpt-4o-mini
embedding:
  provider: openai
  model: text-embedding-3-small
vector_store:
  provider: chroma
  collection_name: default
"""
        settings_file = tmp_path / "settings.yaml"
        settings_file.write_text(config_content)
        with pytest.raises(ValueError, match=r"llm\.provider"):
            load_settings(settings_file)

    def test_load_missing_embedding_provider_raises_with_field_path(
        self, tmp_path: Path
    ) -> None:
        config_content = """
llm:
  provider: openai
  model: gpt-4o-mini
embedding:
  model: text-embedding-3-small
vector_store:
  provider: chroma
  collection_name: default
"""
        settings_file = tmp_path / "settings.yaml"
        settings_file.write_text(config_content)
        with pytest.raises(ValueError, match=r"embedding\.provider"):
            load_settings(settings_file)

    def test_load_missing_vector_store_provider_raises_with_field_path(
        self, tmp_path: Path
    ) -> None:
        config_content = """
llm:
  provider: openai
  model: gpt-4o-mini
embedding:
  provider: openai
  model: text-embedding-3-small
vector_store:
  collection_name: default
"""
        settings_file = tmp_path / "settings.yaml"
        settings_file.write_text(config_content)
        with pytest.raises(ValueError, match=r"vector_store\.provider"):
            load_settings(settings_file)

    def test_load_missing_multiple_fields_reports_all(self, tmp_path: Path) -> None:
        """Missing provider AND model should report both in one error."""
        config_content = """
llm:
  temperature: 0.0
embedding:
  provider: openai
  model: text-embedding-3-small
vector_store:
  provider: chroma
  collection_name: default
"""
        settings_file = tmp_path / "settings.yaml"
        settings_file.write_text(config_content)
        with pytest.raises(ValueError) as exc_info:
            load_settings(settings_file)
        error_msg = str(exc_info.value)
        assert "llm.provider" in error_msg
        assert "llm.model" in error_msg


class TestValidateSettings:
    """Test validate_settings correctly rejects invalid configurations."""

    def test_valid_settings_passes(self) -> None:
        settings = Settings()
        # Should not raise
        validate_settings(settings)

    def test_missing_llm_model_fails(self) -> None:
        settings = Settings()
        settings.llm.model = ""
        with pytest.raises(ValueError, match="llm.model is required"):
            validate_settings(settings)

    def test_invalid_top_k_fails(self) -> None:
        settings = Settings()
        settings.retrieval.top_k = 0
        with pytest.raises(ValueError, match="top_k must be >= 1"):
            validate_settings(settings)

    def test_invalid_hybrid_alpha_fails(self) -> None:
        settings = Settings()
        settings.retrieval.hybrid_alpha = 1.5
        with pytest.raises(ValueError, match="hybrid_alpha must be between"):
            validate_settings(settings)

    def test_invalid_rerank_provider_fails(self) -> None:
        settings = Settings()
        settings.rerank.provider = "invalid"
        with pytest.raises(ValueError, match="rerank.provider must be one of"):
            validate_settings(settings)

    def test_invalid_log_level_fails(self) -> None:
        settings = Settings()
        settings.observability.log_level = "INVALID"
        with pytest.raises(ValueError, match="log_level must be one of"):
            validate_settings(settings)

    def test_multiple_errors_reported(self) -> None:
        settings = Settings()
        settings.llm.model = ""
        settings.retrieval.top_k = 0
        settings.rerank.provider = "invalid"
        with pytest.raises(ValueError) as exc_info:
            validate_settings(settings)
        error_msg = str(exc_info.value)
        assert "llm.model is required" in error_msg
        assert "top_k must be >= 1" in error_msg
        assert "rerank.provider" in error_msg


class TestSettingsRoundtrip:
    """Test that settings can be serialized and validated end-to-end."""

    def test_settings_from_actual_config(self) -> None:
        """Load the actual config/settings.yaml and verify it passes validation."""
        settings = load_settings("config/settings.yaml")
        validate_settings(settings)
        # If we get here without exception, the actual config is valid
        assert settings.llm.provider in {"openai", "azure", "ollama", "deepseek", "claude"}
        assert settings.vector_store.provider in {"chroma", "qdrant", "milvus"}
        assert 0.0 <= settings.retrieval.hybrid_alpha <= 1.0