from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class Settings(BaseSettings):
    """后端配置。

    配置优先从环境变量读取，其次读取项目根目录的 .env。
    字段在应用启动时完成类型和范围校验，避免错误配置进入运行阶段。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(
        default="CoreCoder RAG API",
        validation_alias="APP_NAME",
    )

    mysql_host: str = Field(
        default="127.0.0.1",
        validation_alias="MYSQL_HOST",
    )

    mysql_port: int = Field(
        default=3306,
        ge=1,
        le=65_535,
        validation_alias="MYSQL_PORT",
    )

    mysql_user: str = Field(
        default="root",
        validation_alias="MYSQL_USER",
    )

    mysql_password: str = Field(
        default="",
        validation_alias="MYSQL_PASSWORD",
    )

    mysql_database: str = Field(
        default="corecoder",
        validation_alias="MYSQL_DATABASE",
    )

    api_key: str = Field(
        default="not-configured",
        validation_alias="ALI_API_KEY",
    )

    model: str = Field(
        default="qwen3.7-plus",
        validation_alias="LLM_MODEL",
    )

    base_url: str = Field(
        default=(
            "https://dashscope.aliyuncs.com/"
            "compatible-mode/v1"
        ),
        validation_alias="LLM_BASE_URL",
    )

    knowledge_dir: Path = Field(
        default=Path("knowledge"),
        validation_alias="KNOWLEDGE_DIR",
    )

    max_upload_size_mb: int = Field(
        default=20,
        ge=1,
        le=200,
        validation_alias="MAX_UPLOAD_SIZE_MB",
    )

    rag_top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        validation_alias="RAG_TOP_K",
    )

    rag_max_top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        validation_alias="RAG_MAX_TOP_K",
    )

    rag_score_threshold: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        validation_alias="RAG_SCORE_THRESHOLD",
    )

    qdrant_path: Path = Field(
        default=Path("data/qdrant"),
        validation_alias="QDRANT_PATH",
    )

    qdrant_collection: str = Field(
        default="corecoder_chunks",
        min_length=1,
        validation_alias="QDRANT_COLLECTION",
    )

    agent_max_rounds: int = Field(
        default=15,
        ge=1,
        le=100,
        validation_alias="AGENT_MAX_ROUNDS",
    )

    rag_score_threshold: float = 0.48

    agent_max_context_tokens: int = Field(
        default=128_000,
        ge=1_000,
        validation_alias="AGENT_MAX_CONTEXT_TOKENS",
    )

    knowledge_storage_dir: Path = Path("knowledge")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_top_k(self):
        if self.rag_top_k > self.rag_max_top_k:
            raise ValueError(
                "RAG_TOP_K 不能大于 RAG_MAX_TOP_K"
            )

        return self

    @classmethod
    def from_env(cls):
        """保留原调用方式，并由 Pydantic 完成环境变量加载。"""

        return cls()