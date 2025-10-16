"""
Enhanced PDF Ingestion Pipeline for Sabha Search
Processes PDFs, creates embeddings using Google Gemini, and stores in Chroma DB.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from config import Config, logger
from document_processor import create_document_processor
from embeddings import create_embeddings
from vector_store import create_vector_store

class SabhaIngestionPipeline:
    """
    Complete ingestion pipeline for Sabha Search system.
    Handles PDF processing, embedding generation, and vector store creation.
    """
    
    def __init__(self):
        """Initialize the ingestion pipeline."""
        self.document_processor = create_document_processor()
        self.embeddings = create_embeddings()
        self.vector_store = create_vector_store(self.embeddings)
        
        logger.info("Initialized Sabha Ingestion Pipeline")
    
    def ingest_documents(
        self,
        pdf_directory: Optional[str] = None,
        force_recreate: bool = False
    ) -> bool:
        """
        Complete ingestion process: load PDFs, process, embed, and store.
        
        Args:
            pdf_directory: Directory containing PDF files
            force_recreate: Whether to recreate the vector store from scratch
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if vector store already exists and has data
            if not force_recreate and self.vector_store.load_existing():
                info = self.vector_store.get_collection_info()
                logger.info(f"Using existing vector store with {info.get('document_count', 0)} documents")
                return True
            
            # Process documents
            logger.info("Starting document processing...")
            documents = self.document_processor.process_documents(pdf_directory)
            
            if not documents:
                logger.error("No documents were processed successfully")
                return False
            
            # Get and log document statistics
            stats = self.document_processor.get_document_stats(documents)
            logger.info(f"Document processing completed. Stats: {stats}")
            
            # Create vector store from documents
            logger.info("Creating vector store and generating embeddings...")
            self.vector_store.create_from_documents(documents)
            
            # Persist the vector store
            self.vector_store.persist()
            
            # Get final collection info
            info = self.vector_store.get_collection_info()
            logger.info(f"✅ Ingestion completed successfully!")
            logger.info(f"📊 Final collection info: {info}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Ingestion failed: {str(e)}")
            return False
    
    async def ingest_documents_async(
        self,
        pdf_directory: Optional[str] = None,
        force_recreate: bool = False,
        batch_size: int = 100
    ) -> bool:
        """
        Asynchronous version of document ingestion for better performance.
        
        Args:
            pdf_directory: Directory containing PDF files
            force_recreate: Whether to recreate the vector store from scratch
            batch_size: Batch size for embedding generation
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check existing vector store
            if not force_recreate and self.vector_store.load_existing():
                info = self.vector_store.get_collection_info()
                logger.info(f"Using existing vector store with {info.get('document_count', 0)} documents")
                return True
            
            # Process documents
            logger.info("Starting async document processing...")
            documents = self.document_processor.process_documents(pdf_directory)
            
            if not documents:
                logger.error("No documents were processed successfully")
                return False
            
            # Get document statistics
            stats = self.document_processor.get_document_stats(documents)
            logger.info(f"Document processing completed. Stats: {stats}")
            
            # Extract text content for batch embedding
            texts = [doc.page_content for doc in documents]
            
            # Generate embeddings asynchronously
            logger.info("Generating embeddings asynchronously...")
            embeddings_list = await self.embeddings.embed_documents_async(texts, batch_size)
            
            if len(embeddings_list) != len(documents):
                logger.warning(f"Embedding count mismatch: {len(embeddings_list)} vs {len(documents)}")
            
            # Create vector store
            logger.info("Creating vector store...")
            # Filter documents that have corresponding embeddings
            valid_documents = documents[:len(embeddings_list)]
            self.vector_store.create_from_documents(valid_documents)
            
            # Persist the vector store
            self.vector_store.persist()
            
            # Get final collection info
            info = self.vector_store.get_collection_info()
            logger.info(f"✅ Async ingestion completed successfully!")
            logger.info(f"📊 Final collection info: {info}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Async ingestion failed: {str(e)}")
            return False
    
    def update_documents(self, pdf_directory: Optional[str] = None) -> bool:
        """
        Update the vector store with new documents (incremental update).
        
        Args:
            pdf_directory: Directory containing PDF files
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("Starting incremental document update...")
            
            # Load existing vector store
            if not self.vector_store.load_existing():
                logger.warning("No existing vector store found, performing full ingestion")
                return self.ingest_documents(pdf_directory)
            
            # Process new documents
            documents = self.document_processor.process_documents(pdf_directory)
            
            if not documents:
                logger.info("No new documents to process")
                return True
            
            # Add new documents to existing vector store
            doc_ids = self.vector_store.add_documents(documents)
            logger.info(f"Added {len(doc_ids)} new document chunks")
            
            # Persist updates
            self.vector_store.persist()
            
            # Get updated collection info
            info = self.vector_store.get_collection_info()
            logger.info(f"✅ Update completed! Total documents: {info.get('document_count', 0)}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Document update failed: {str(e)}")
            return False

def main():
    """Main function to run the ingestion pipeline."""
    try:
        # Validate configuration
        Config.validate_config()
        
        # Create and run pipeline
        pipeline = SabhaIngestionPipeline()
        
        # Check command line arguments
        import argparse
        parser = argparse.ArgumentParser(description="Sabha Search PDF Ingestion Pipeline")
        parser.add_argument("--pdf-dir", type=str, help="Directory containing PDF files")
        parser.add_argument("--force-recreate", action="store_true", help="Force recreate vector store")
        parser.add_argument("--async", action="store_true", help="Use async processing")
        parser.add_argument("--update", action="store_true", help="Incremental update mode")
        
        args = parser.parse_args()
        
        if args.update:
            success = pipeline.update_documents(args.pdf_dir)
        elif getattr(args, 'async'):
            success = asyncio.run(pipeline.ingest_documents_async(
                args.pdf_dir, 
                args.force_recreate
            ))
        else:
            success = pipeline.ingest_documents(args.pdf_dir, args.force_recreate)
        
        if success:
            logger.info("🎉 Pipeline execution completed successfully!")
            sys.exit(0)
        else:
            logger.error("💥 Pipeline execution failed!")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
