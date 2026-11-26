import os
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    

    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen3.5:4b"

    database_url: str = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5432/ragdb")
    
    embedding_dim: int = 768

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()