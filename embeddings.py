"""
Embeddings module for Sabha Search system.
Handles both HuggingFace embeddings (for ingestion) and Google Gemini embeddings (for chat).
"""

import asyncio
import logging
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

class SabhaEmbeddings:
    """
    Custom embeddings class that uses HuggingFace embeddings for ingestion
    and document processing. Gemini is only used for the chat interface.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialize the embeddings model with HuggingFace multilingual model.
        
        Args:
            model_name: The name of the HuggingFace model to use
        """
        self.model_name = model_name
        self._embeddings: Optional[Embeddings] = None
        self._initialize_embeddings()
    
    def _initialize_embeddings(self) -> None:
        """Initialize the HuggingFace embeddings model."""
        try:
            # Use HuggingFace embeddings for document processing
            # This model supports Malayalam and other multilingual content
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={'device': 'cpu'},  # Use CPU for compatibility
                encode_kwargs={'normalize_embeddings': True}  # Normalize for better similarity search
            )
            logger.info(f"Successfully initialized HuggingFace embeddings: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {str(e)}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.
        
        Args:
            texts: List of text documents to embed
            
        Returns:
            List of embedding vectors
        """
        if not self._embeddings:
            raise RuntimeError("Embeddings not initialized")
        
        try:
            logger.info(f"Embedding {len(texts)} documents")
            embeddings = self._embeddings.embed_documents(texts)
            logger.info(f"Successfully embedded {len(texts)} documents")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to embed documents: {str(e)}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.
        
        Args:
            text: Query text to embed
            
        Returns:
            Embedding vector for the query
        """
        if not self._embeddings:
            raise RuntimeError("Embeddings not initialized")
        
        try:
            logger.debug(f"Embedding query: {text[:100]}...")
            embedding = self._embeddings.embed_query(text)
            logger.debug("Successfully embedded query")
            return embedding
        except Exception as e:
            logger.error(f"Failed to embed query: {str(e)}")
            raise
    
    async def embed_documents_async(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Asynchronously embed documents in batches.
        
        Args:
            texts: List of text documents to embed
            batch_size: Number of documents to process in each batch
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
            
            try:
                # Run embedding in executor to avoid blocking
                loop = asyncio.get_event_loop()
                batch_embeddings = await loop.run_in_executor(
                    None, self.embed_documents, batch
                )
                all_embeddings.extend(batch_embeddings)
                
                # Small delay to avoid rate limiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Failed to process batch {i//batch_size + 1}: {str(e)}")
                # Continue with next batch instead of failing completely
                continue
        
        logger.info(f"Successfully embedded {len(all_embeddings)} out of {len(texts)} documents")
        return all_embeddings

def create_embeddings() -> SabhaEmbeddings:
    """
    Factory function to create embeddings instance.
    
    Returns:
        Configured SabhaEmbeddings instance
    """
    return SabhaEmbeddings()