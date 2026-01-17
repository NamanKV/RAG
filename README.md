# RAG Application with Gemini AI

A complete Retrieval Augmented Generation (RAG) application built with Google's Gemini AI, FastAPI, and Streamlit. This application allows you to upload documents (PDF/Word) and ask questions about them, with the system providing accurate answers based on the document content.

## 🌟 Features

- **Document Upload**: Support for PDF and Word documents
- **Intelligent Chunking**: Automatically splits documents into manageable chunks with overlap
- **Semantic Search**: Uses Gemini embeddings for finding relevant information
- **Context-Aware Answers**: Generates answers using Gemini LLM with retrieved context
- **Source Citations**: Shows which parts of documents were used to generate answers
- **REST API**: FastAPI backend for easy integration
- **User-Friendly UI**: Streamlit interface for non-technical users
- **Modular Design**: Can be used as a tool by AI agents

## 📋 Architecture Overview

### Complete Pipeline

```
Document Upload → Load & Chunk → Generate Embeddings → Store in ChromaDB
                                                              ↓
User Question → Generate Query Embedding → Retrieve Similar Chunks → LLM Answer
```

### Components

1. **Document Loader** (`modules/document_loader.py`)
   - Loads PDF and Word documents
   - Splits text into chunks with overlap
   - Preserves metadata (source, page, etc.)

2. **Embeddings Generator** (`modules/embeddings.py`)
   - Converts text to 768-dimensional vectors using Gemini
   - Handles batch processing with rate limiting
   - Optimizes embeddings for different task types

3. **Vector Store** (`modules/vector_store.py`)
   - Manages ChromaDB operations
   - Stores embeddings with metadata
   - Performs similarity search

4. **RAG Engine** (`modules/rag_engine.py`)
   - Orchestrates the complete RAG pipeline
   - Handles document indexing
   - Processes queries with context retrieval

5. **FastAPI Backend** (`rag_app/api.py`)
   - REST API endpoints
   - File upload handling
   - Request/response validation

6. **Streamlit UI** (`streamlit_app.py`)
   - Chat interface
   - Document management
   - Source visualization

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd GenAI
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure environment variables**:
   - Copy `.env.example` to `.env`:
     ```bash
     copy .env.example .env
     ```
   - Edit `.env` and add your Gemini API key:
     ```
     GEMINI_API_KEY=your_actual_api_key_here
     ```

## 💻 Usage

### Starting the Application

You need to run both the FastAPI backend and Streamlit frontend:

1. **Start FastAPI Backend** (Terminal 1):
   ```bash
   python rag_app/api.py
   ```
   Or using uvicorn:
   ```bash
   uvicorn rag_app.api:app --reload
   ```
   
   API will be available at: `http://localhost:8000`
   API Documentation: `http://localhost:8000/docs`

2. **Start Streamlit UI** (Terminal 2):
   ```bash
   streamlit run streamlit_app.py
   ```
   
   UI will open automatically at: `http://localhost:8501`

### Using the Application

1. **Upload Documents**:
   - Click "Browse files" in the sidebar
   - Select a PDF or Word document
   - Click "Upload & Index"
   - Wait for indexing to complete

2. **Ask Questions**:
   - Type your question in the chat input
   - Press Enter or click Send
   - View the answer with source citations
   - Check sources in the expandable section

3. **Manage Database**:
   - View statistics in the sidebar
   - Clear all documents if needed

## 🔧 API Endpoints

### POST /upload
Upload and index a document.

**Request**: Multipart form data with file
**Response**:
```json
{
  "message": "Document indexed successfully",
  "file_name": "example.pdf",
  "num_chunks": 45,
  "num_embeddings": 45
}
```

### POST /query
Ask a question about uploaded documents.

**Request**:
```json
{
  "question": "What is the main topic?",
  "n_results": 5,
  "return_sources": true
}
```

**Response**:
```json
{
  "answer": "The main topic is...",
  "num_sources": 3,
  "sources": [
    {
      "text": "...",
      "metadata": {...},
      "similarity_score": 0.85
    }
  ]
}
```

### GET /stats
Get database statistics.

**Response**:
```json
{
  "total_documents": 150,
  "collection_name": "documents"
}
```

### DELETE /clear
Clear all indexed documents.

**Response**:
```json
{
  "message": "Database cleared successfully"
}
```

## 🔌 Using as an Agent Tool

The RAG application can be easily integrated with AI agents:

```python
from rag_app.modules.rag_engine import RAGEngine

# Initialize the engine
engine = RAGEngine(
    api_key="your_api_key",
    chroma_db_path="./chroma_db"
)

# Index documents
engine.index_document("path/to/document.pdf")

# Query
result = engine.query("What is the main topic?")
print(result["answer"])
```

Or use the REST API:

```python
import requests

# Upload document
files = {"file": open("document.pdf", "rb")}
requests.post("http://localhost:8000/upload", files=files)

# Query
payload = {"question": "What is the main topic?"}
response = requests.post("http://localhost:8000/query", json=payload)
print(response.json()["answer"])
```

## 📚 Key Concepts Explained

### What is RAG?

RAG (Retrieval Augmented Generation) combines two approaches:
1. **Retrieval**: Find relevant information from a knowledge base
2. **Generation**: Use an LLM to generate answers based on retrieved information

### Why RAG?

- **Reduces Hallucination**: LLM answers based on actual documents
- **Provides Sources**: Can cite where information came from
- **Up-to-date Information**: Uses recent documents without retraining
- **Domain-specific**: Customizable with your own documents

### How Embeddings Work

Embeddings convert text into numerical vectors that capture semantic meaning:
- Similar texts → Similar vectors
- Example: "car" and "automobile" have similar embeddings
- Enables semantic search (meaning-based, not keyword-based)

### Why ChromaDB?

- Runs locally (no cloud dependency)
- Simple API
- Persistent storage
- Good for small to medium datasets

## 🛠️ Configuration

All configuration is managed through environment variables in `.env`:

```env
# Gemini API Key (required)
GEMINI_API_KEY=your_key_here

# Vector Database Path
CHROMA_DB_PATH=./chroma_db

# Server Configuration
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
STREAMLIT_PORT=8501
```

## 📁 Project Structure

```
GenAI/
├── rag_app/
│   ├── modules/
│   │   ├── __init__.py
│   │   ├── document_loader.py    # PDF/Word loading and chunking
│   │   ├── embeddings.py         # Gemini embedding generation
│   │   ├── vector_store.py       # ChromaDB operations
│   │   └── rag_engine.py         # Complete RAG pipeline
│   ├── api.py                    # FastAPI application
│   └── config.py                 # Configuration management
├── streamlit_app.py              # Streamlit UI
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment template
├── .env                         # Your configuration (create this)
├── README.md                    # This file
├── chroma_db/                   # Vector database storage (auto-created)
└── data/                        # Sample documents (optional)
```

## 🔍 Troubleshooting

### API Not Starting

- Ensure the `.env` file exists with a valid `GEMINI_API_KEY`
- Check if port 8000 is already in use
- Verify all dependencies are installed

### Streamlit Cannot Connect

- Make sure FastAPI is running first
- Check that FastAPI is accessible at `http://localhost:8000`
- Try `http://localhost:8000/health` in your browser

### Document Upload Fails

- Check file format (only PDF and DOCX supported)
- Ensure the file is not corrupted
- Check API logs for specific error messages

### Query Returns Empty Results

- Make sure documents are uploaded and indexed
- Check database statistics in the sidebar
- Try more specific questions

## 📝 License

This project is created for educational purposes.

## 🙏 Acknowledgments

- Google Gemini AI for embeddings and LLM
- FastAPI for the excellent web framework
- Streamlit for making UI development easy
- ChromaDB for local vector storage

## 📧 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the detailed comments in the code
3. Check FastAPI docs at `/docs` endpoint
4. Ensure your Gemini API key is valid and has quota

---

**Happy Learning! 🚀**
