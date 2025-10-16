"""
Configuration module for Sabha Search system.
Handles environment variables and application settings.
"""

import os
import logging
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for Sabha Search system."""
    
    # API Configuration
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    
    # Database Configuration
    CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "sabha_documents")
    
    # PDF Processing Configuration
    PDF_DATA_PATH: str = os.getenv("PDF_DATA_PATH", "./data")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Retrieval Configuration
    DEFAULT_K: int = int(os.getenv("DEFAULT_K", "5"))
    SEARCH_TYPE: str = os.getenv("SEARCH_TYPE", "similarity")
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate that required configuration is present."""
        if not cls.GOOGLE_API_KEY or cls.GOOGLE_API_KEY == 'your_google_api_key_here':
            logger.warning("GOOGLE_API_KEY not configured. Some features may use fallback implementations.")
        
        # Create directories if they don't exist
        Path(cls.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
        Path(cls.PDF_DATA_PATH).mkdir(parents=True, exist_ok=True)
        
        return True

def setup_logging() -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('sabha_search.log')
        ]
    )

# Initialize logging
setup_logging()
logger = logging.getLogger(__name__)