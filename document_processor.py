"""
Document processing module for Sabha Search system.
Handles PDF loading, text chunking, and document preprocessing.
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Any
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import Config

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    Handles loading and processing of PDF documents for semantic search.
    Optimized for multilingual content including Malayalam.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Size of text chunks (defaults to config value)
            chunk_overlap: Overlap between chunks (defaults to config value)
            separators: List of separators for text splitting
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        
        # Separators optimized for multilingual content
        self.separators = separators or [
            "\n\n",  # Paragraph breaks
            "\n",    # Line breaks
            ".",     # Sentence endings
            "?",     # Question marks
            "!",     # Exclamation marks
            ";",     # Semicolons
            ",",     # Commas
            " ",     # Spaces
            ""       # Character level (last resort)
        ]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
        )
        
        logger.info(
            f"Initialized DocumentProcessor with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """
        Load a single PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects
        """
        try:
            logger.info(f"Loading PDF: {file_path}")
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata.update({
                    "source_file": os.path.basename(file_path),
                    "file_path": file_path,
                    "file_type": "pdf"
                })
            
            logger.info(f"Successfully loaded {len(documents)} pages from {file_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {str(e)}")
            return []
    
    def load_pdfs_from_directory(self, directory: str = None) -> List[Document]:
        """
        Load all PDF files from a directory.
        
        Args:
            directory: Directory path (defaults to config PDF_DATA_PATH)
            
        Returns:
            List of all loaded documents
        """
        directory = directory or Config.PDF_DATA_PATH
        directory_path = Path(directory)
        
        if not directory_path.exists():
            logger.error(f"Directory does not exist: {directory}")
            return []
        
        all_documents = []
        pdf_files = list(directory_path.glob("*.pdf"))
        
        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return []
        
        logger.info(f"Found {len(pdf_files)} PDF files in {directory}")
        
        for pdf_file in pdf_files:
            documents = self.load_pdf(str(pdf_file))
            all_documents.extend(documents)
        
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks for better semantic search.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of chunked documents
        """
        if not documents:
            logger.warning("No documents provided for chunking")
            return []
        
        try:
            logger.info(f"Chunking {len(documents)} documents")
            chunked_docs = self.text_splitter.split_documents(documents)
            
            # Add chunk metadata
            for i, chunk in enumerate(chunked_docs):
                chunk.metadata.update({
                    "chunk_id": i,
                    "chunk_size": len(chunk.page_content),
                    "total_chunks": len(chunked_docs)
                })
            
            logger.info(f"Created {len(chunked_docs)} chunks from {len(documents)} documents")
            return chunked_docs
            
        except Exception as e:
            logger.error(f"Failed to chunk documents: {str(e)}")
            return []
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text content for better search quality.
        
        Args:
            text: Raw text content
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        # Remove special characters that might interfere with search
        # (Be careful with Malayalam text - only remove clearly unwanted chars)
        import re
        text = re.sub(r'[^\w\s\u0D00-\u0D7F.,!?;:()\-\[\]{}"]', ' ', text)
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[-]{2,}', '--', text)
        
        return text.strip()
    
    def process_documents(self, directory: str = None) -> List[Document]:
        """
        Complete pipeline: load PDFs, preprocess, and chunk documents.
        
        Args:
            directory: Directory containing PDF files
            
        Returns:
            List of processed and chunked documents ready for embedding
        """
        logger.info("Starting document processing pipeline")
        
        # Load documents
        documents = self.load_pdfs_from_directory(directory)
        if not documents:
            logger.error("No documents loaded, stopping processing")
            return []
        
        # Preprocess text content
        for doc in documents:
            doc.page_content = self.preprocess_text(doc.page_content)
        
        # Remove empty documents
        documents = [doc for doc in documents if doc.page_content.strip()]
        logger.info(f"Remaining documents after preprocessing: {len(documents)}")
        
        # Chunk documents
        chunked_docs = self.chunk_documents(documents)
        
        # Filter out very small chunks
        min_chunk_size = 50  # Minimum meaningful chunk size
        chunked_docs = [
            doc for doc in chunked_docs 
            if len(doc.page_content.strip()) >= min_chunk_size
        ]
        
        logger.info(f"Final processed chunks: {len(chunked_docs)}")
        return chunked_docs
    
    def get_document_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Get statistics about the processed documents.
        
        Args:
            documents: List of documents
            
        Returns:
            Dictionary containing document statistics
        """
        if not documents:
            return {}
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        source_files = set(doc.metadata.get("source_file", "unknown") for doc in documents)
        
        stats = {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "average_chunk_size": total_chars / len(documents) if documents else 0,
            "unique_source_files": len(source_files),
            "source_files": list(source_files),
            "chunk_size_distribution": {
                "min": min(len(doc.page_content) for doc in documents),
                "max": max(len(doc.page_content) for doc in documents),
                "avg": total_chars / len(documents)
            }
        }
        
        return stats

def create_document_processor() -> DocumentProcessor:
    """
    Factory function to create a DocumentProcessor instance.
    
    Returns:
        Configured DocumentProcessor instance
    """
    return DocumentProcessor()