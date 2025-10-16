# Sabha Search 🔍

A semantic search system for Kerala Legislative Assembly documents, supporting multilingual content (Malayalam and English). Built with LangChain, Google Gemini API, and Chroma DB.

## 🌟 Features

- **Multilingual Support**: Handles Malayalam and English content seamlessly
- **Semantic Search**: Advanced similarity search using Google Gemini embeddings
- **Question Answering**: Intelligent QA system with context-aware responses
- **Production Ready**: Modular, asynchronous, and error-resilient architecture
- **Easy Setup**: Automated installation and configuration

## 🏗️ Architecture

```
Sabha Search
├── config.py              # Configuration management
├── embeddings.py          # Google Gemini embeddings wrapper
├── document_processor.py  # PDF processing and chunking
├── vector_store.py        # Chroma DB integration
├── ingest_pdfs.py         # Document ingestion pipeline
├── query.py              # Query and QA system
└── setup.py              # Setup and installation
```

## 📋 Prerequisites

- Python 3.8+
- Google API key with Generative AI access
- Windows PowerShell (for Windows users)

## 🚀 Quick Start

### 1. Setup Environment

```powershell
# Clone or navigate to your project directory
cd "d:\Github\sabha search"

# Run setup script
python setup.py
```

### 2. Configure API Key

Edit the `.env` file and add your Google API key:

```env
GOOGLE_API_KEY=your_actual_api_key_here
```

### 3. Add Documents

Place your PDF files in the `data/` directory:

```
data/
├── 33.pdf
├── 34 24.pdf
├── 35 24.pdf
└── ...
```

### 4. Ingest Documents

```powershell
# Basic ingestion
python ingest_pdfs.py

# With custom directory
python ingest_pdfs.py --pdf-dir "path/to/pdfs"

# Force recreate vector store
python ingest_pdfs.py --force-recreate

# Async processing (faster)
python ingest_pdfs.py --async
```

### 5. Start Querying

```powershell
# Interactive mode
python query.py --interactive

# Single query
python query.py --query "കേരള നിയമസഭാ ബിൽ നമ്പർ 12 എന്താണ്?"

# Show document summary
python query.py --summary
```

## 🔧 Configuration

All configuration is managed in `config.py` and can be overridden via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | - | Google Generative AI API key (required) |
| `CHROMA_DB_PATH` | `./chroma_db` | Vector database storage path |
| `PDF_DATA_PATH` | `./data` | PDF files directory |
| `CHUNK_SIZE` | `1000` | Text chunk size for processing |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `DEFAULT_K` | `5` | Default number of results to retrieve |

## 🎯 Usage Examples

### Basic Search

```python
from query import SabhaQuerySystem

# Initialize system
query_system = SabhaQuerySystem()

# Simple similarity search
docs = query_system.simple_search("മുഖ്യമന്ത്രി", k=3)

# Question answering
result = query_system.qa_search("What is Bill Number 12 about?")
print(result['answer'])
```

### Batch Processing

```python
# Process multiple questions
questions = [
    "കേരള നിയമസഭാ ബിൽ നമ്പർ 12 എന്താണ്?",
    "What are the main provisions of the latest budget?",
    "സഭയിൽ പാസാക്കിയ പുതിയ നിയമങ്ങൾ എന്തെല്ലാം?"
]

results = query_system.multi_query_search(questions)
```

### Advanced Configuration

```python
from document_processor import DocumentProcessor
from embeddings import SabhaEmbeddings
from vector_store import SabhaVectorStore

# Custom document processor
processor = DocumentProcessor(
    chunk_size=1500,
    chunk_overlap=300,
    separators=["\n\n", "\n", ".", "!", "?"]
)

# Process documents
docs = processor.process_documents("./custom_data")
```

## 🔄 Ingestion Pipeline

The ingestion pipeline processes documents in several stages:

1. **Document Loading**: PDF files are loaded using PyPDFLoader
2. **Text Preprocessing**: Content is cleaned and normalized
3. **Chunking**: Documents are split into manageable chunks
4. **Embedding Generation**: Google Gemini creates vector embeddings
5. **Vector Storage**: Embeddings are stored in Chroma DB

### Pipeline Options

```powershell
# Standard ingestion
python ingest_pdfs.py

# Incremental update (add new documents only)
python ingest_pdfs.py --update

# Async processing for better performance
python ingest_pdfs.py --async

# Custom settings
python ingest_pdfs.py --pdf-dir "custom/path" --force-recreate
```

## 🤖 Query System

### Search Types

1. **Simple Search**: Direct similarity search
   ```python
   docs = query_system.simple_search("query", k=5)
   ```

2. **QA Search**: Question answering with context
   ```python
   result = query_system.qa_search("What is this about?")
   ```

3. **Retrieval QA**: End-to-end retrieval and answering
   ```python
   result = query_system.retrieval_qa_search("Explain the bill")
   ```

### Multilingual Queries

The system automatically detects language and responds appropriately:

```python
# Malayalam query -> Malayalam response
result = query_system.qa_search("ഈ ബിൽ എന്താണ് ചെയ്യുന്നത്?")

# English query -> English response
result = query_system.qa_search("What does this bill do?")
```

## 📊 Monitoring and Debugging

### Logging

All operations are logged with different levels:

```python
import logging
logging.basicConfig(level=logging.INFO)

# Logs are saved to 'sabha_search.log'
```

### Document Statistics

```python
# Get processing statistics
stats = processor.get_document_stats(documents)

# Get vector store information
info = vector_store.get_collection_info()
```

## ⚡ Performance Optimization

### Async Processing

For large document collections, use async processing:

```python
import asyncio

pipeline = SabhaIngestionPipeline()
success = await pipeline.ingest_documents_async(batch_size=50)
```

### Caching Recommendations

1. **Vector Store Persistence**: Automatically handled by Chroma DB
2. **Embedding Caching**: Consider caching embeddings for frequently accessed documents
3. **Query Caching**: Implement caching for common queries

## 🛠️ Troubleshooting

### Common Issues

1. **API Key Error**:
   ```
   ValueError: GOOGLE_API_KEY is required
   ```
   Solution: Add your Google API key to `.env` file

2. **No Vector Store Found**:
   ```
   No existing vector store found
   ```
   Solution: Run `python ingest_pdfs.py` first

3. **Import Errors**:
   ```
   ImportError: No module named 'langchain_google_genai'
   ```
   Solution: Run `python setup.py` or `pip install -r requirements.txt`

### Debug Mode

Enable detailed logging:

```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

## 🔮 Future Enhancements

- [ ] **Query Refinement**: Auto-suggest related queries
- [ ] **Multi-document Summarization**: Summarize across multiple documents
- [ ] **Advanced Filtering**: Filter by date, document type, etc.
- [ ] **Performance Metrics**: Track search quality and response times
- [ ] **Web Interface**: Flask/FastAPI web application
- [ ] **OCR Integration**: Support for scanned PDFs
- [ ] **Export Features**: Export search results to various formats

## 📝 Dependencies

- **LangChain**: Document processing and chaining
- **ChromaDB**: Vector database for embeddings
- **Google Generative AI**: Embeddings and LLM
- **PyPDF**: PDF document processing
- **Python-dotenv**: Environment variable management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Kerala Legislative Assembly for document access
- Google for Generative AI API
- LangChain community for excellent tools
- Chroma team for the vector database

---

For more information or support, please check the documentation or raise an issue in the repository.