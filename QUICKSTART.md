# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Configure Your API Key

Edit the `.env` file and add your Gemini API key:
```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Get your API key from: https://makersuite.google.com/app/apikey

### Step 2: Start the FastAPI Backend

Open a terminal and run:
```bash
# Make sure you're in the GenAI directory
cd c:\Users\INNAKV2\GenAI

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Start FastAPI server
python rag_app/api.py
```

Keep this terminal running. The API will be at: http://localhost:8000

### Step 3: Start the Streamlit UI

Open a NEW terminal and run:
```bash
# Navigate to GenAI directory
cd c:\Users\INNAKV2\GenAI

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Start Streamlit
streamlit run streamlit_app.py
```

The UI will open automatically in your browser at: http://localhost:8501

## 📚 Usage

1. **Upload Documents**
   - Click "Browse files" in the sidebar
   - Select a PDF or Word document
   - Click "Upload & Index"

2. **Ask Questions**
   - Type your question in the chat box
   - Press Enter
   - View the answer with sources

## 🔧 Troubleshooting

### "Module not found" error
Make sure the virtual environment is activated:
```bash
.\venv\Scripts\Activate.ps1
```

### "GEMINI_API_KEY not found"
Edit `.env` file and add your API key.

### Port already in use
Change the port in `.env` file:
```
FASTAPI_PORT=8001
```

## 📖 Detailed Explanations

Every Python file contains detailed comments explaining:
- What the code does
- Why it's designed that way
- How different components work together
- Key concepts and technical details

Read the README.md for complete documentation.

## 🎯 Using as an Agent Tool

See `main.py` for programmatic usage examples.

To use in your agent:
```python
from rag_app.modules.rag_engine import RAGEngine

engine = RAGEngine(
    api_key="your_api_key",
    chroma_db_path="./chroma_db"
)

# Index document
engine.index_document("document.pdf")

# Query
result = engine.query("Your question?")
print(result["answer"])
```

## 📝 Next Steps

1. ✅ Configure `.env` with your API key
2. ✅ Start FastAPI backend
3. ✅ Start Streamlit UI
4. ✅ Upload a test document
5. ✅ Ask questions and explore!

Happy Learning! 🚀
