"""
Vector store module for Sabha Search system.
Handles Chroma DB operations for storing and querying document embeddings.
"""

import logging
import os
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from config import Config

logger = logging.getLogger(__name__)

class SabhaVectorStore:
    """
    Custom vector store wrapper for Chroma DB with enhanced functionality
    for the Sabha Search system.
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: str = None,
        collection_name: str = None
    ):
        """
        Initialize the vector store.
        
        Args:
            embeddings: Embeddings model instance
            persist_directory: Directory to persist the vector store
            collection_name: Name of the collection
        """
        self.embeddings = embeddings
        self.persist_directory = persist_directory or Config.CHROMA_DB_PATH
        self.collection_name = collection_name or Config.COLLECTION_NAME
        self.vectorstore: Optional[Chroma] = None
        
        # Ensure directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
        
        logger.info(
            f"Initialized SabhaVectorStore with collection '{self.collection_name}' "
            f"in '{self.persist_directory}'"
        )
    
    def _initialize_vectorstore(self) -> None:
        """Initialize the Chroma vectorstore."""
        try:
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory
            )
            logger.info("Successfully initialized Chroma vectorstore")
        except Exception as e:
            logger.error(f"Failed to initialize vectorstore: {str(e)}")
            raise
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of documents to add
            
        Returns:
            List of document IDs
        """
        if not documents:
            logger.warning("No documents provided to add")
            return []
        
        if not self.vectorstore:
            self._initialize_vectorstore()
        
        try:
            logger.info(f"Adding {len(documents)} documents to vector store")
            
            # Generate unique IDs for documents
            doc_ids = [f"doc_{i}_{hash(doc.page_content[:100])}" for i, doc in enumerate(documents)]
            
            # Add documents with IDs
            self.vectorstore.add_documents(documents, ids=doc_ids)
            
            logger.info(f"Successfully added {len(documents)} documents")
            return doc_ids
            
        except Exception as e:
            logger.error(f"Failed to add documents: {str(e)}")
            raise
    
    def create_from_documents(self, documents: List[Document]) -> "SabhaVectorStore":
        """
        Create a new vector store from documents.
        
        Args:
            documents: List of documents to create the store from
            
        Returns:
            Self instance for chaining
        """
        if not documents:
            raise ValueError("No documents provided")
        
        try:
            logger.info(f"Creating vector store from {len(documents)} documents")
            
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.persist_directory
            )
            
            logger.info("Successfully created vector store from documents")
            return self
            
        except Exception as e:
            logger.error(f"Failed to create vector store from documents: {str(e)}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform similarity search.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Metadata filter
            
        Returns:
            List of similar documents
        """
        if not self.vectorstore:
            self._initialize_vectorstore()
        
        k = k or Config.DEFAULT_K
        
        try:
            logger.debug(f"Performing similarity search for: {query[:100]}...")
            
            results = self.vectorstore.similarity_search(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.debug(f"Found {len(results)} similar documents")
            return results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {str(e)}")
            return []
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = None,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[Document, float]]:
        """
        Perform similarity search with relevance scores.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Metadata filter
            
        Returns:
            List of tuples (document, score)
        """
        if not self.vectorstore:
            self._initialize_vectorstore()
        
        k = k or Config.DEFAULT_K
        
        try:
            logger.debug(f"Performing similarity search with scores for: {query[:100]}...")
            
            results = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter=filter
            )
            
            logger.debug(f"Found {len(results)} similar documents with scores")
            return results
            
        except Exception as e:
            logger.error(f"Similarity search with scores failed: {str(e)}")
            return []
    
    def as_retriever(
        self,
        search_type: str = None,
        search_kwargs: Optional[Dict[str, Any]] = None
    ):
        """
        Create a retriever from the vector store.
        
        Args:
            search_type: Type of search ("similarity", "mmr", etc.)
            search_kwargs: Additional search arguments
            
        Returns:
            Retriever instance
        """
        if not self.vectorstore:
            self._initialize_vectorstore()
        
        search_type = search_type or Config.SEARCH_TYPE
        search_kwargs = search_kwargs or {"k": Config.DEFAULT_K}
        
        try:
            retriever = self.vectorstore.as_retriever(
                search_type=search_type,
                search_kwargs=search_kwargs
            )
            
            logger.info(f"Created retriever with search_type='{search_type}'")
            return retriever
            
        except Exception as e:
            logger.error(f"Failed to create retriever: {str(e)}")
            raise
    
    def delete_collection(self) -> bool:
        """
        Delete the entire collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.vectorstore:
                self.vectorstore.delete_collection()
                self.vectorstore = None
            
            logger.info(f"Deleted collection '{self.collection_name}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete collection: {str(e)}")
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Dictionary with collection information
        """
        if not self.vectorstore:
            self._initialize_vectorstore()
        
        try:
            # Get collection stats from Chroma client
            client = chromadb.PersistentClient(path=self.persist_directory)
            collection = client.get_collection(name=self.collection_name)
            
            count = collection.count()
            
            info = {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory,
                "embedding_function": str(type(self.embeddings).__name__)
            }
            
            logger.debug(f"Collection info: {info}")
            return info
            
        except Exception as e:
            logger.error(f"Failed to get collection info: {str(e)}")
            return {}
    
    def persist(self) -> None:
        """Persist the vector store to disk."""
        if self.vectorstore:
            try:
                self.vectorstore.persist()
                logger.info("Vector store persisted successfully")
            except Exception as e:
                logger.error(f"Failed to persist vector store: {str(e)}")
        else:
            logger.warning("No vector store to persist")
    
    def load_existing(self) -> bool:
        """
        Load an existing vector store from disk.
        
        Returns:
            True if loaded successfully, False otherwise
        """
        try:
            if os.path.exists(self.persist_directory):
                self._initialize_vectorstore()
                info = self.get_collection_info()
                
                if info.get("document_count", 0) > 0:
                    logger.info(
                        f"Loaded existing vector store with {info['document_count']} documents"
                    )
                    return True
                else:
                    logger.warning("Vector store exists but is empty")
                    return False
            else:
                logger.info("No existing vector store found")
                return False
                
        except Exception as e:
            logger.error(f"Failed to load existing vector store: {str(e)}")
            return False

def create_vector_store(embeddings: Embeddings) -> SabhaVectorStore:
    """
    Factory function to create a SabhaVectorStore instance.
    
    Args:
        embeddings: Embeddings model instance
        
    Returns:
        Configured SabhaVectorStore instance
    """
    return SabhaVectorStore(embeddings)