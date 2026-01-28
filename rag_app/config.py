"""
Configuration Module
=====================

This module handles all configuration settings for the RAG application.

Key Concepts:
-------------
1. Environment Variables: Sensitive data like API keys should never be hardcoded.
   We use python-dotenv to load them from a .env file.

2. Pydantic Settings: Provides validation and type checking for configuration values.
   This ensures that required settings are present and in the correct format.

3. Centralized Configuration: All settings are managed in one place, making it
   easy to update and maintain.

How it works:
-------------
- The Settings class inherits from BaseSettings (pydantic)
- It automatically loads values from environment variables
- Default values are provided for optional settings
- The settings object is created once and imported by other modules
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    Attributes:
        AZURE_OPENAI_API_KEY: API key for Azure OpenAI
        AZURE_OPENAI_ENDPOINT: Azure OpenAI endpoint URL
        AZURE_OPENAI_DEPLOYMENT_NAME: Azure OpenAI deployment name
        CHROMA_DB_PATH: Path where ChromaDB will store vector embeddings
        FASTAPI_HOST: Host address for FastAPI server
        FASTAPI_PORT: Port number for FastAPI server
        STREAMLIT_PORT: Port number for Streamlit UI
        EMBEDDING_MODEL: Name of the embedding model
        LLM_MODEL: Name of the LLM model
    """
    
    # Azure OpenAI Configuration
    AZURE_OPENAI_API_KEY: str
    AZURE_OPENAI_ENDPOINT: str
    AZURE_OPENAI_DEPLOYMENT_NAME: str
    
    # Vector Database Configuration
    CHROMA_DB_PATH: str = "./chroma_db"
    
    # Server Configuration
    FASTAPI_HOST: str = "0.0.0.0"
    FASTAPI_PORT: int = 8000
    STREAMLIT_PORT: int = 8501
    
    # Model Configuration
    EMBEDDING_MODEL: str = "text-embedding-ada-002"
    LLM_MODEL: str = "gpt-4o"
    
    # API Timeout Configuration (in seconds)
    API_TIMEOUT: int = 180  # Increased timeout for embedding generation
    API_MAX_RETRIES: int = 3  # Number of retry attempts for API calls
    
    class Config:
        """Pydantic configuration"""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


def get_settings() -> Settings:
    """
    Factory function to create and return a Settings instance.
    
    This function creates a new Settings object each time it's called,
    loading values from environment variables.
    
    Returns:
        Settings: Configuration object with all application settings
        
    Raises:
        ValidationError: If required settings are missing or invalid
    """
    return Settings()


# Create a global settings instance that can be imported by other modules
settings = get_settings()


# Ensure the ChromaDB directory exists
def ensure_chroma_db_exists():
    """
    Creates the ChromaDB directory if it doesn't exist.
    
    This function is called during initialization to ensure the vector
    database has a valid storage location.
    """
    Path(settings.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)


# Initialize on import
ensure_chroma_db_exists()
