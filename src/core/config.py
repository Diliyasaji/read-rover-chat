from typing import Optional
from pydantic import Field
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """
    Global application configuration loaded from environment variables.
    Compatible with Pydantic v2.
    """

    app_name: str = "ReadRover Chat Service"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False, env="DEBUG")

    azure_openai_api_key: str = Field(..., env="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: str = Field(..., env="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_version: str = Field(
        default="2024-05-01-preview",
        env="AZURE_OPENAI_API_VERSION",
    )
    azure_openai_chat_deployment: str = Field(
        default="gpt-4o",
        env="AZURE_OPENAI_CHAT_DEPLOYMENT"
    )
    azure_openai_embed_deployment: str = Field(
        default="text-embedding-3-large",
        env="AZURE_OPENAI_EMBED_DEPLOYMENT"
    )

    chroma_persist_dir: str = Field(default="./chroma", env="CHROMA_PERSIST_DIR")
    chroma_api_key: Optional[str] = Field(default=None, env="CHROMA_API_KEY")
    chroma_tenant: Optional[str] = Field(default=None, env="CHROMA_TENANT")
    chroma_database: Optional[str] = Field(default=None, env="CHROMA_DATABASE")
    chroma_server_url: Optional[str] = Field(default=None, env="CHROMA_SERVER_URL")

    sql_server: Optional[str] = Field(default=None, env="SQL_SERVER")
    sql_database: Optional[str] = Field(default=None, env="SQL_DATABASE")
    sql_username: Optional[str] = Field(default=None, env="SQL_USERNAME")
    sql_password: Optional[str] = Field(default=None, env="SQL_PASSWORD")

    rag_default_k: int = Field(default=5, env="RAG_DEFAULT_K")
    chunk_size: int = Field(default=200, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=40, env="CHUNK_OVERLAP")
    temperature: float = Field(default=0.4, env="CHAT_TEMPERATURE")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        case_sensitive=False,
    )


settings = Settings()
