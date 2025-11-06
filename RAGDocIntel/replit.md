# On-Premise RAG Pipeline for Document Intelligence

## Overview
A secure, air-gapped capable Retrieval-Augmented Generation (RAG) system for enterprise document Q&A using FAISS vector search, LangChain orchestration, and local model inference.

## Architecture

### Core Components
1. **Document Processor** (`document_processor.py`)
   - Supports: PDF, DOCX, TXT, XLSX, PPTX formats
   - Text extraction with fallback encoding
   - Multi-sheet Excel and multi-slide PowerPoint support

2. **Vector Store** (`vector_store.py`)
   - FAISS IndexFlatL2 for similarity search
   - sentence-transformers (all-MiniLM-L6-v2) for embeddings
   - Persistent storage with pickle serialization

3. **Advanced Chunking** (`advanced_chunking.py`)
   - Basic: Character-based with smart boundaries
   - Recursive: LangChain recursive splitter
   - Semantic: Paragraph-aware splitting
   - Hybrid: Combined semantic + character approach

4. **RAG Pipeline** (`rag_pipeline.py`)
   - LangChain integration
   - google/flan-t5-small for local LLM inference
   - Fallback extractive QA mode
   - Context retrieval with similarity scores

5. **Collection Manager** (`collection_manager.py`)
   - Multiple knowledge base support
   - Isolated document collections
   - Per-collection statistics

## Features

### MVP Features (Implemented)
- ✅ Multi-format document upload (PDF, DOCX, TXT, XLSX, PPTX)
- ✅ Configurable text chunking with multiple strategies
- ✅ FAISS vector indexing with persistent storage
- ✅ Local embeddings (all-MiniLM-L6-v2)
- ✅ Local LLM inference (google/flan-t5-small)
- ✅ Question-answering with source citations
- ✅ Streamlit web interface

### Phase 2 Features (Implemented)
- ✅ Conversation history tracking
- ✅ Semantic query caching for performance
- ✅ Multi-turn dialogue support
- ✅ Advanced chunking strategies (4 types)
- ✅ Excel and PowerPoint support
- ✅ Session export to JSON
- ✅ Collection management framework

### Deployment Configuration
- **Port**: 5000 (webview)
- **Environment**: On-premise / Air-gapped compatible
- **Storage**: Local filesystem
  - Vector store: `vector_store/`
  - Collections: `collections/`
  - Uploads: `uploaded_documents/`

## Security & Privacy
- No external API calls required
- All models run locally (CPU-optimized)
- Data never leaves the server
- Suitable for air-gapped deployment

## Model Configuration
- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2
  - Dimension: 384
  - Runs on CPU
  - Offline capable
  
- **LLM**: google/flan-t5-small
  - Seq2Seq architecture
  - ~80MB model size
  - CPU inference
  - Fallback to extractive QA if initialization fails

## Usage

### Document Upload
1. Navigate to "Document Upload" tab
2. Select chunking strategy:
   - **Basic**: Fast, character-based
   - **Recursive**: Smart boundary detection
   - **Semantic**: Preserves paragraph meaning
   - **Hybrid**: Best of semantic + character
3. Configure chunk size (200-1500 chars) and overlap (0-200 chars)
4. Upload files (supports multiple)

### Q&A Interface
1. Navigate to "Q&A Interface" tab
2. Adjust "Retrieved Chunks" (1-10) for context
3. Enter question
4. View answer with source citations
5. Cached responses load instantly

### Conversation History
1. Navigate to "Conversation History" tab
2. View all Q&A interactions
3. Export session to JSON for audit logs
4. Clear history or cache as needed

## Technical Stack
- **Python**: 3.11
- **Framework**: Streamlit
- **Vector DB**: FAISS (CPU)
- **LLM Framework**: LangChain
- **Embedding**: sentence-transformers
- **Text Processing**: PyPDF2, python-docx, openpyxl, python-pptx

## Performance Optimizations
1. **Caching**:
   - Query results cached in session state
   - Vector store resource caching
   - RAG pipeline resource caching

2. **Chunking**:
   - Configurable strategies for optimal retrieval
   - Overlap prevents context loss at boundaries

3. **Retrieval**:
   - Adjustable top-k for precision/recall tradeoff
   - L2 distance scoring for relevance

## Future Enhancements
- Larger LLM support (Mistral-7B, Llama-2)
- OCR for images and scanned documents
- Multi-language support
- Advanced query optimization
- Document versioning
- User access control

## Troubleshooting

### LLM Initialization Fails
- Falls back to extractive QA mode
- Check model compatibility (Seq2Seq vs Causal)
- Verify sufficient memory

### No Text Extracted
- Check file format compatibility
- Verify file isn't corrupted
- Try different encoding for text files

### Poor Answer Quality
- Increase retrieved chunks (top_k)
- Try different chunking strategy
- Verify documents contain relevant info
- Check chunk size (too small/large affects quality)

## Project Structure
```
.
├── app.py                    # Main Streamlit application
├── document_processor.py     # Document parsing & extraction
├── vector_store.py           # FAISS vector operations
├── rag_pipeline.py          # RAG workflow orchestration
├── advanced_chunking.py     # Multiple chunking strategies
├── collection_manager.py    # Knowledge base management
├── pyproject.toml           # Python dependencies
├── vector_store/            # Persisted FAISS index
├── collections/             # Multi-KB storage
└── uploaded_documents/      # Temporary upload storage
```
