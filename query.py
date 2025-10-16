"""
Enhanced Query System for Sabha Search
Implements LangChain pipeline for semantic search and question answering.
"""

import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document

from config import Config, logger
from embeddings import create_embeddings
from vector_store import create_vector_store

class SabhaQuerySystem:
    """
    Advanced query system for Sabha Search with multilingual support
    and context-aware question answering.
    """
    
    def __init__(self):
        """Initialize the query system."""
        self.embeddings = create_embeddings()
        self.vector_store = create_vector_store(self.embeddings)
        self.llm = None
        self.qa_chain = None
        self.retriever = None
        
        self._initialize_llm()
        self._load_vector_store()
        
        logger.info("Initialized Sabha Query System")
    
    def _initialize_llm(self) -> None:
        """Initialize the Google Gemini LLM."""
        try:
            Config.validate_config()
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                google_api_key=Config.GOOGLE_API_KEY,
                temperature=0.3,
                convert_system_message_to_human=True
            )
            logger.info("Successfully initialized Google Gemini LLM")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {str(e)}")
            raise
    
    def _load_vector_store(self) -> None:
        """Load the existing vector store."""
        try:
            if self.vector_store.load_existing():
                self.retriever = self.vector_store.as_retriever(
                    search_kwargs={"k": Config.DEFAULT_K}
                )
                logger.info("Successfully loaded vector store")
            else:
                logger.warning("No existing vector store found. Please run ingestion first.")
        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            raise
    
    def _create_qa_chain(self, chain_type: str = "stuff") -> None:
        """
        Create the QA chain with custom prompt.
        
        Args:
            chain_type: Type of QA chain ("stuff", "map_reduce", etc.)
        """
        # Custom prompt template for multilingual support
        prompt_template = """
You are an expert assistant helping users find information from Kerala Legislative Assembly documents. 
The documents may contain content in Malayalam, English, or both languages.

Context information from the documents:
{context}

Question: {question}

Instructions:
1. Answer based ONLY on the provided context from the documents
2. If the question is in Malayalam, try to respond in Malayalam when possible
3. If the question is in English, respond in English
4. If the answer is not found in the context, clearly state "I cannot find this information in the provided documents"
5. Include relevant page numbers or document references when available
6. Be concise but comprehensive in your response

Answer:"""

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        try:
            self.qa_chain = load_qa_chain(
                llm=self.llm,
                chain_type=chain_type,
                prompt=prompt
            )
            logger.info(f"Created QA chain with type '{chain_type}'")
        except Exception as e:
            logger.error(f"Failed to create QA chain: {str(e)}")
            raise
    
    def simple_search(
        self,
        query: str,
        k: int = None,
        include_scores: bool = False
    ) -> List[Document] | List[Tuple[Document, float]]:
        """
        Perform simple similarity search without LLM processing.
        
        Args:
            query: Search query
            k: Number of results to return
            include_scores: Whether to include similarity scores
            
        Returns:
            List of relevant documents or (document, score) tuples
        """
        if not self.retriever:
            raise RuntimeError("Vector store not loaded. Please run ingestion first.")
        
        k = k or Config.DEFAULT_K
        
        try:
            logger.debug(f"Performing simple search: {query[:100]}...")
            
            if include_scores:
                results = self.vector_store.similarity_search_with_score(query, k=k)
            else:
                results = self.vector_store.similarity_search(query, k=k)
            
            logger.info(f"Found {len(results)} relevant documents")
            return results
            
        except Exception as e:
            logger.error(f"Simple search failed: {str(e)}")
            return []
    
    def qa_search(
        self,
        question: str,
        k: int = None,
        chain_type: str = "stuff"
    ) -> Dict[str, Any]:
        """
        Perform question-answering search using LLM.
        
        Args:
            question: Question to answer
            k: Number of documents to retrieve for context
            chain_type: Type of QA chain to use
            
        Returns:
            Dictionary containing answer and metadata
        """
        if not self.retriever:
            raise RuntimeError("Vector store not loaded. Please run ingestion first.")
        
        k = k or Config.DEFAULT_K
        
        try:
            logger.info(f"Processing QA search: {question[:100]}...")
            
            # Retrieve relevant documents
            docs = self.simple_search(question, k=k)
            
            if not docs:
                return {
                    "answer": "No relevant documents found for your question.",
                    "source_documents": [],
                    "confidence": 0.0
                }
            
            # Create QA chain if not exists
            if not self.qa_chain:
                self._create_qa_chain(chain_type)
            
            # Generate answer using the QA chain
            result = self.qa_chain({
                "input_documents": docs,
                "question": question
            })
            
            response = {
                "answer": result["output_text"],
                "source_documents": docs,
                "question": question,
                "num_sources": len(docs),
                "chain_type": chain_type
            }
            
            logger.info("QA search completed successfully")
            return response
            
        except Exception as e:
            logger.error(f"QA search failed: {str(e)}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "source_documents": [],
                "confidence": 0.0
            }
    
    def retrieval_qa_search(self, question: str, k: int = None) -> Dict[str, Any]:
        """
        Use RetrievalQA for end-to-end question answering.
        
        Args:
            question: Question to answer
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing answer and metadata
        """
        if not self.retriever:
            raise RuntimeError("Vector store not loaded. Please run ingestion first.")
        
        try:
            # Update retriever with custom k
            if k:
                self.retriever.search_kwargs["k"] = k
            
            # Create RetrievalQA chain
            retrieval_qa = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True
            )
            
            logger.info(f"Processing RetrievalQA: {question[:100]}...")
            
            result = retrieval_qa({"query": question})
            
            response = {
                "answer": result["result"],
                "source_documents": result["source_documents"],
                "question": question,
                "num_sources": len(result["source_documents"])
            }
            
            logger.info("RetrievalQA completed successfully")
            return response
            
        except Exception as e:
            logger.error(f"RetrievalQA failed: {str(e)}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "source_documents": [],
                "confidence": 0.0
            }
    
    def multi_query_search(self, questions: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple questions in batch.
        
        Args:
            questions: List of questions to process
            
        Returns:
            List of response dictionaries
        """
        results = []
        
        for i, question in enumerate(questions):
            logger.info(f"Processing question {i+1}/{len(questions)}")
            result = self.qa_search(question)
            results.append(result)
        
        return results
    
    def get_document_summary(self, source_filter: Optional[str] = None) -> Dict[str, Any]:
        """
        Get a summary of available documents in the vector store.
        
        Args:
            source_filter: Filter by source file name
            
        Returns:
            Dictionary containing document summary
        """
        try:
            info = self.vector_store.get_collection_info()
            
            # Get sample documents to analyze content
            sample_docs = self.vector_store.similarity_search("", k=10)
            
            # Extract metadata
            sources = set()
            total_chars = 0
            
            for doc in sample_docs:
                if source_filter and source_filter not in doc.metadata.get("source_file", ""):
                    continue
                sources.add(doc.metadata.get("source_file", "unknown"))
                total_chars += len(doc.page_content)
            
            summary = {
                "total_documents": info.get("document_count", 0),
                "unique_sources": len(sources),
                "source_files": list(sources),
                "average_content_length": total_chars / len(sample_docs) if sample_docs else 0,
                "collection_name": info.get("collection_name", ""),
                "persist_directory": info.get("persist_directory", "")
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to get document summary: {str(e)}")
            return {}

def main():
    """Main function for interactive querying."""
    try:
        # Initialize query system
        query_system = SabhaQuerySystem()
        
        # Check command line arguments
        import argparse
        parser = argparse.ArgumentParser(description="Sabha Search Query System")
        parser.add_argument("--query", type=str, help="Question to ask")
        parser.add_argument("--interactive", action="store_true", help="Start interactive mode")
        parser.add_argument("--summary", action="store_true", help="Show document summary")
        parser.add_argument("--k", type=int, default=5, help="Number of documents to retrieve")
        
        args = parser.parse_args()
        
        if args.summary:
            summary = query_system.get_document_summary()
            print("\n📊 Document Summary:")
            for key, value in summary.items():
                print(f"  {key}: {value}")
            return
        
        if args.query:
            # Single query mode
            print(f"\n🔍 Question: {args.query}")
            result = query_system.qa_search(args.query, k=args.k)
            
            print(f"\n💡 Answer: {result['answer']}")
            print(f"\n📚 Sources ({result['num_sources']} documents):")
            for i, doc in enumerate(result['source_documents'][:3], 1):
                source = doc.metadata.get('source_file', 'Unknown')
                content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                print(f"  {i}. {source}: {content_preview}")
        
        elif args.interactive:
            # Interactive mode
            print("\n🔍 Sabha Search - Interactive Mode")
            print("Type 'exit' to quit, 'summary' for document info")
            print("-" * 50)
            
            while True:
                try:
                    question = input("\n❓ Your question: ").strip()
                    
                    if question.lower() == 'exit':
                        break
                    elif question.lower() == 'summary':
                        summary = query_system.get_document_summary()
                        print("\n📊 Document Summary:")
                        for key, value in summary.items():
                            print(f"  {key}: {value}")
                        continue
                    elif not question:
                        continue
                    
                    result = query_system.qa_search(question, k=args.k)
                    
                    print(f"\n💡 Answer: {result['answer']}")
                    print(f"\n📚 Sources ({result['num_sources']} documents):")
                    for i, doc in enumerate(result['source_documents'][:3], 1):
                        source = doc.metadata.get('source_file', 'Unknown')
                        content_preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
                        print(f"  {i}. {source}: {content_preview}")
                    
                except KeyboardInterrupt:
                    break
                except Exception as e:
                    print(f"❌ Error: {str(e)}")
        else:
            print("Please provide --query, --interactive, or --summary option")
            parser.print_help()
    
    except Exception as e:
        logger.error(f"Query system failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
