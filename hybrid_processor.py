"""
Hybrid Document Processor for Sabha Search
Smart logic: Uses normal PDF extraction for searchable PDFs, OCR for scanned PDFs
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import Config

logger = logging.getLogger(__name__)

class HybridDocumentProcessor:
    """
    Smart document processor that automatically chooses the best extraction method:
    - Searchable PDFs: Normal text extraction
    - Scanned/Image PDFs: OCR with Tesseract
    """
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        min_text_threshold: int = 50,
        ocr_language: str = 'eng'
    ):
        """
        Initialize the hybrid document processor.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            min_text_threshold: Minimum chars to consider text extraction successful
            ocr_language: Tesseract language (eng for English, mal for Malayalam)
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        self.min_text_threshold = min_text_threshold
        self.ocr_language = ocr_language
        
        # Text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", "?", "!", ";", ",", " ", ""],
            length_function=len,
        )
        
        # Check OCR availability
        self.ocr_available = self._check_ocr_availability()
        
        logger.info(f"Initialized Hybrid DocumentProcessor - OCR available: {self.ocr_available}")
    
    def _check_ocr_availability(self) -> bool:
        """Check if OCR dependencies are available."""
        try:
            import pytesseract
            
            # Try to set Tesseract path for Windows
            common_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            
            for path in common_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    logger.info(f"Found Tesseract at: {path}")
                    break
            
            # Test if Tesseract works
            version = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract OCR available: version {version}")
            return True
            
        except Exception as e:
            logger.warning(f"OCR not available: {e}")
            return False
    
    def _is_searchable_pdf(self, pdf_path: str) -> Tuple[bool, List[Document]]:
        """
        Check if PDF has searchable text content.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (is_searchable, documents)
        """
        try:
            logger.debug(f"Testing searchability of {pdf_path}")
            
            # Try normal PDF extraction
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            
            if not documents:
                return False, []
            
            # Add metadata
            for doc in documents:
                doc.metadata.update({
                    "source_file": os.path.basename(pdf_path),
                    "file_path": pdf_path,
                    "file_type": "pdf",
                    "extraction_method": "text"
                })
            
            # Check content quality
            total_chars = sum(len(doc.page_content.strip()) for doc in documents)
            avg_chars = total_chars / len(documents) if documents else 0
            
            # Count pages with substantial content
            substantial_pages = sum(
                1 for doc in documents 
                if len(doc.page_content.strip()) >= self.min_text_threshold
            )
            
            # Consider searchable if:
            # 1. Average content per page is good
            # 2. At least some pages have substantial content
            # 3. Not just page headers
            is_searchable = (
                avg_chars >= self.min_text_threshold and
                substantial_pages > 0 and
                not self._is_only_page_headers(documents)
            )
            
            logger.info(
                f"{pdf_path}: {'✅ Searchable' if is_searchable else '❌ Needs OCR'} "
                f"(avg: {avg_chars:.1f} chars, substantial: {substantial_pages}/{len(documents)} pages)"
            )
            
            return is_searchable, documents
            
        except Exception as e:
            logger.error(f"Error checking PDF searchability {pdf_path}: {e}")
            return False, []
    
    def _is_only_page_headers(self, documents: List[Document]) -> bool:
        """Check if documents contain only page headers like 'Page X of Y'."""
        if not documents:
            return True
        
        header_count = 0
        for doc in documents[:10]:  # Check first 10 pages
            content = doc.page_content.strip().lower()
            # Check for typical page header patterns
            if (len(content) < 30 and 
                ('page' in content and 'of' in content)):
                header_count += 1
        
        return header_count > len(documents[:10]) * 0.7
    
    def _extract_with_ocr(self, pdf_path: str) -> List[Document]:
        """
        Extract text using OCR for scanned PDFs.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of documents with OCR-extracted text
        """
        if not self.ocr_available:
            logger.error(f"OCR not available for {pdf_path}")
            return []
        
        try:
            import pytesseract
            import pdf2image
            from PIL import Image
            
            logger.info(f"Starting OCR extraction for {pdf_path}")
            
            # Convert PDF to images
            try:
                # Set poppler path for Windows
                poppler_path = os.path.join(os.getcwd(), "poppler", "poppler-24.02.0", "Library", "bin")
                
                images = pdf2image.convert_from_path(
                    pdf_path,
                    dpi=150,  # Reduced DPI for faster processing
                    first_page=1,
                    last_page=3,  # Process first 3 pages per PDF
                    fmt='PNG',
                    poppler_path=poppler_path
                )
            except Exception as e:
                logger.error(f"Failed to convert PDF to images: {e}")
                logger.error("Install poppler-utils: winget install poppler")
                return []
            
            documents = []
            
            for page_num, image in enumerate(images):
                try:
                    logger.debug(f"OCR processing page {page_num + 1}")
                    
                    # Perform OCR
                    ocr_text = pytesseract.image_to_string(
                        image,
                        lang=self.ocr_language,
                        config='--psm 6'  # Single uniform block of text
                    )
                    
                    # Clean OCR text
                    cleaned_text = self._clean_ocr_text(ocr_text)
                    
                    if len(cleaned_text.strip()) > 20:  # Only keep meaningful content
                        doc = Document(
                            page_content=cleaned_text,
                            metadata={
                                "source": pdf_path,
                                "page": page_num,
                                "page_label": str(page_num + 1),
                                "source_file": os.path.basename(pdf_path),
                                "file_path": pdf_path,
                                "file_type": "pdf",
                                "extraction_method": "ocr",
                                "ocr_language": self.ocr_language
                            }
                        )
                        documents.append(doc)
                        logger.debug(f"OCR extracted {len(cleaned_text)} chars from page {page_num + 1}")
                
                except Exception as e:
                    logger.warning(f"OCR failed for page {page_num + 1}: {e}")
                    continue
            
            logger.info(f"OCR completed for {pdf_path}: {len(documents)} pages extracted")
            return documents
            
        except Exception as e:
            logger.error(f"OCR extraction failed for {pdf_path}: {e}")
            return []
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean OCR extracted text."""
        if not text:
            return ""
        
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove common OCR artifacts
        text = re.sub(r'[|\\\\]', '', text)
        
        # Remove lines that are too short (likely artifacts)
        lines = text.split('\n')
        cleaned_lines = [line.strip() for line in lines if len(line.strip()) > 3]
        
        return '\n'.join(cleaned_lines).strip()
    
    def process_pdf(self, pdf_path: str) -> List[Document]:
        """
        Process a single PDF using the appropriate method.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of processed documents
        """
        logger.info(f"Processing PDF: {pdf_path}")
        
        # First, check if PDF is searchable
        is_searchable, documents = self._is_searchable_pdf(pdf_path)
        
        if is_searchable:
            logger.info(f"✅ Using text extraction for {os.path.basename(pdf_path)}")
            return documents
        else:
            logger.info(f"🔍 Using OCR for {os.path.basename(pdf_path)}")
            return self._extract_with_ocr(pdf_path)
    
    def process_directory(self, directory: str = None) -> List[Document]:
        """
        Process all PDFs in directory using hybrid approach.
        
        Args:
            directory: Directory containing PDFs
            
        Returns:
            List of all processed documents
        """
        directory = directory or Config.PDF_DATA_PATH
        directory_path = Path(directory)
        
        if not directory_path.exists():
            logger.error(f"Directory does not exist: {directory}")
            return []
        
        pdf_files = list(directory_path.glob("*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return []
        
        logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        all_documents = []
        searchable_count = 0
        ocr_count = 0
        
        for pdf_file in pdf_files:
            documents = self.process_pdf(str(pdf_file))
            
            if documents:
                all_documents.extend(documents)
                
                # Count extraction methods
                method = documents[0].metadata.get('extraction_method', 'unknown')
                if method == 'text':
                    searchable_count += 1
                elif method == 'ocr':
                    ocr_count += 1
                
                logger.info(f"✅ {pdf_file.name}: {len(documents)} pages processed ({method})")
            else:
                logger.warning(f"❌ {pdf_file.name}: No content extracted")
        
        logger.info(
            f"Processing complete: {len(all_documents)} total documents. "
            f"Searchable PDFs: {searchable_count}, OCR PDFs: {ocr_count}"
        )
        
        return all_documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents for better search."""
        if not documents:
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
            
            logger.info(f"Created {len(chunked_docs)} chunks")
            return chunked_docs
            
        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            return documents
    
    def process_and_chunk(self, directory: str = None) -> List[Document]:
        """
        Complete pipeline: process PDFs and chunk them.
        
        Args:
            directory: Directory containing PDFs
            
        Returns:
            List of chunked documents ready for embedding
        """
        logger.info("Starting hybrid document processing pipeline")
        
        # Process all PDFs
        documents = self.process_directory(directory)
        
        if not documents:
            logger.error("No documents processed")
            return []
        
        # Clean and filter documents
        cleaned_docs = []
        for doc in documents:
            cleaned_content = self._clean_text(doc.page_content)
            if len(cleaned_content.strip()) >= 30:  # Keep meaningful content
                doc.page_content = cleaned_content
                cleaned_docs.append(doc)
        
        logger.info(f"After cleaning: {len(cleaned_docs)} documents")
        
        # Chunk documents
        chunked_docs = self.chunk_documents(cleaned_docs)
        
        logger.info(f"Final output: {len(chunked_docs)} chunks ready for embedding")
        return chunked_docs
    
    def _clean_text(self, text: str) -> str:
        """Clean text content."""
        if not text:
            return ""
        
        import re
        
        # Remove excessive whitespace
        text = " ".join(text.split())
        
        # Preserve Malayalam text, remove problematic special chars
        text = re.sub(r'[^\w\s\u0D00-\u0D7F.,!?;:()\-\[\]{}"]', ' ', text)
        
        return text.strip()

def create_hybrid_processor() -> HybridDocumentProcessor:
    """Factory function to create hybrid processor."""
    return HybridDocumentProcessor()