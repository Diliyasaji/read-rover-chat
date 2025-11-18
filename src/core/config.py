"""Configuration management for ReadRover Chat Service."""
from typing import Optional
from pydantic import Field
from dotenv import load_dotenv

try:
    from pydantic_settings import BaseSettings
except ImportError:
    # Fallback for pydantic < 2.0
    try:
        from pydantic import BaseSettings
    except ImportError:
        raise ImportError(
            "BaseSettings not found. Please install pydantic-settings: "
            "pip install pydantic-settings>=2.0"
        )

load_dotenv()


class Settings(BaseSettings):
    """
    Global application configuration loaded from environment variables.
    Compatible with Pydantic v2.
    """

    app_name: str = "ReadRover Chat Service"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False, env="DEBUG")
    
    # Azure OpenAI
    azure_openai_api_key: Optional[str] = Field(default=None, env="AZURE_OPENAI_API_KEY")
    azure_openai_endpoint: Optional[str] = Field(default=None, env="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_version: str = Field(default="2024-05-01-preview", env="AZURE_OPENAI_API_VERSION")
    azure_openai_chat_deployment: str = Field(default="gpt-4o", env="AZURE_OPENAI_CHAT_DEPLOYMENT")
    azure_openai_embed_deployment: Optional[str] = Field(default=None, env="AZURE_OPENAI_EMBED_DEPLOYMENT")
    azure_openai_guardrail_deployment: str = Field(default="gpt-4o-mini", env="AZURE_OPENAI_GUARDRAIL_DEPLOYMENT")
    
    # ChromaDB
    chroma_persist_dir: str = Field(default="./chroma", env="CHROMA_PERSIST_DIR")
    chroma_api_key: Optional[str] = Field(default=None, env="CHROMA_API_KEY")
    chroma_tenant: Optional[str] = Field(default=None, env="CHROMA_TENANT")
    chroma_database: Optional[str] = Field(default=None, env="CHROMA_DATABASE")
    chroma_server_url: Optional[str] = Field(default=None, env="CHROMA_SERVER_URL")
    chroma_base_url: Optional[str] = Field(default=None, env="CHROMA_BASE_URL")
    chroma_ssl: Optional[str] = Field(default=None, env="CHROMA_SSL")

    sql_server: Optional[str] = Field(default=None, env="SQL_SERVER")
    sql_database: Optional[str] = Field(default=None, env="SQL_DATABASE")
    sql_username: Optional[str] = Field(default=None, env="SQL_USERNAME")
    sql_password: Optional[str] = Field(default=None, env="SQL_PASSWORD")

    rag_default_k: int = Field(default=5, env="RAG_DEFAULT_K")
    chunk_size: int = Field(default=200, env="CHUNK_SIZE")
    chunk_overlap: int = Field(default=40, env="CHUNK_OVERLAP")
    temperature: float = Field(default=0.4, env="CHAT_TEMPERATURE")
    
    # Context & Language Enforcement
    allowed_languages: str = Field(default="en", env="ALLOWED_LANGUAGES")  # Comma-separated
    block_non_english: bool = Field(default=True, env="BLOCK_NON_ENGLISH")
    block_off_topic: bool = Field(default=True, env="BLOCK_OFF_TOPIC")
    guardrail_mode: str = Field(default="strict", env="GUARDRAIL_MODE")  # strict, moderate, permissive
    
    # Conversation Memory
    max_conversation_history: int = Field(default=50, env="MAX_CONVERSATION_HISTORY")
    max_context_for_llm: int = Field(default=10, env="MAX_CONTEXT_FOR_LLM")
    session_expiry_hours: float = Field(default=3.0, env="SESSION_EXPIRY_HOURS")
    
    # Anti-Hallucination
    min_search_confidence: float = Field(default=0.7, env="MIN_SEARCH_CONFIDENCE")
    max_search_distance: float = Field(default=1.5, env="MAX_SEARCH_DISTANCE")
    require_tool_results: bool = Field(default=True, env="REQUIRE_TOOL_RESULTS")
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore",  # Ignore extra fields from .env
    }
    
    def validate_azure_credentials(self) -> bool:
        """Validate that required Azure OpenAI credentials are set."""
        missing = []
        if not self.azure_openai_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.azure_openai_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_openai_embed_deployment:
            missing.append("AZURE_OPENAI_EMBED_DEPLOYMENT")
        
        if missing:
            raise ValueError(
                f"Missing required Azure OpenAI environment variables: {', '.join(missing)}. "
                "Please set these in your environment or .env file."
            )
        return True




# Global settings instance - lazy validation
settings = Settings()

# Validate credentials only when first accessed (not at import time)
_validated = False

def get_settings() -> Settings:
    """Get settings with validation."""
    global _validated
    if not _validated:
        settings.validate_azure_credentials()
        _validated = True
    return settings
