# RAG Application with Azure OpenAI

A production-ready Retrieval-Augmented Generation (RAG) application powered by Azure OpenAI's GPT-4o and text-embedding-ada-002 models. This application enables semantic search and question-answering over your documents using state-of-the-art AI technology.

## 🌟 Features

- **Document Processing**: Upload and index PDF and DOCX documents
- **Semantic Search**: Find relevant information using AI-powered embeddings
- **Intelligent Q&A**: Get accurate answers from your documents with source citations
- **Multiple Interfaces**:
  - 🌐 FastAPI REST API
  - 💻 Streamlit Web UI
  - 🐍 Python Library
- **Vector Storage**: Local ChromaDB for fast similarity search
- **Production Ready**: Async support, error handling, and logging

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Azure OpenAI API access
- API Key and Endpoint

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/NamanKV/GenAI-RAG.git
cd GenAI-RAG
```

2. **Create virtual environment**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # Windows
source venv/bin/activate      # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**
Create a `.env` file:
```env
# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o

# Database
CHROMA_DB_PATH=./chroma_db

# Server Configuration
FASTAPI_HOST=0.0.0.0
FASTAPI_PORT=8000
STREAMLIT_PORT=8501
```

### Running the Application

**Option 1: FastAPI Server**
```bash
python rag_app/api.py
```
Access API docs at: http://localhost:8000/docs

**Option 2: Streamlit UI**
```bash
streamlit run streamlit_app.py
```
Access UI at: http://localhost:8501

**Option 3: Python Library**
```python
from rag_app.modules.rag_engine import RAGEngine

engine = RAGEngine(
    api_key="your_key",
    endpoint="https://your-resource.openai.azure.com/",
    chroma_db_path="./chroma_db"
)

# Index a document
engine.index_document("document.pdf")

# Query
result = engine.query("What is the main topic?")
print(result["answer"])
```

## 📚 Documentation

- **[Learning Guide](LEARNING_GUIDE.md)** - Comprehensive guide explaining all concepts
- **[Quick Start](QUICKSTART.md)** - Get started in 5 minutes
- **[API Documentation](http://localhost:8000/docs)** - Interactive API docs (when server is running)

## 🏗️ Architecture

```
User Interface Layer
├── Streamlit UI (Web Interface)
├── FastAPI REST API
└── Direct Python API

Application Layer
└── RAG Engine (Orchestrator)
    ├── Document Loader (PDF/DOCX processing)
    ├── Embedding Generator (Azure OpenAI ada-002)
    └── Vector Store (ChromaDB)

Infrastructure Layer
├── Azure OpenAI (gpt-4o, text-embedding-ada-002)
└── ChromaDB (Local vector database)
```

## 🔧 Technology Stack

- **AI/ML**: Azure OpenAI (GPT-4o, text-embedding-ada-002)
- **Web Framework**: FastAPI, Streamlit
- **Vector Database**: ChromaDB
- **Document Processing**: PyPDF2, python-docx
- **Configuration**: Pydantic, python-dotenv

## 📖 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload` | POST | Upload and index a document |
| `/query` | POST | Ask a question about your documents |
| `/stats` | GET | Get database statistics |
| `/clear` | DELETE | Clear all indexed documents |
| `/health` | GET | Health check |

## 🎯 Use Cases

- **Knowledge Management**: Index company documents and enable semantic search
- **Research Assistant**: Query academic papers and research documents
- **Customer Support**: Build a chatbot that answers from documentation
- **Legal/Compliance**: Search through contracts and legal documents
- **Education**: Create Q&A systems for educational materials

## 🔒 Security

- API keys stored in environment variables
- CORS configured for production
- Input validation with Pydantic
- Error handling and logging

## 📊 Performance

- **Embedding Model**: text-embedding-ada-002 (1536 dimensions)
- **LLM Model**: GPT-4o (latest and most capable)
- **Vector Search**: Sub-second retrieval from ChromaDB
- **Scalability**: Async API support

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Azure OpenAI for providing state-of-the-art AI models
- ChromaDB for efficient vector storage
- FastAPI and Streamlit for excellent developer experience

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Built with ❤️ using Azure OpenAI and Python**
