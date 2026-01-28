"""
FastAPI Application
===================

This module provides a REST API interface for the RAG application.

What is FastAPI?
----------------
FastAPI is a modern, fast web framework for building APIs with Python.
Key features:
- Automatic API documentation (Swagger UI)
- Data validation using Pydantic
- Async support for better performance
- Easy to use and learn

Why use an API?
---------------
1. Separation of concerns: Backend logic separate from UI
2. Multiple clients: Can be used by web UI, mobile apps, other services
3. Agent integration: Easy for AI agents to interact with
4. Scalability: Can be deployed independently

API Endpoints:
--------------
1. POST /upload - Upload and index a document
2. POST /query - Ask a question and get an answer
3. GET /stats - Get database statistics
4. DELETE /clear - Clear all indexed documents
5. GET /health - Health check endpoint

How it works:
-------------
1. Client sends HTTP request to endpoint
2. FastAPI validates request data
3. Endpoint calls RAG engine methods
4. Response is returned as JSON
5. Automatic documentation at /docs
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import os
import tempfile
import sys

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.rag_engine import RAGEngine
from config import settings


# Pydantic models for request/response validation
class QueryRequest(BaseModel):
    """
    Request model for query endpoint.
    
    Attributes:
        question: The user's question
        n_results: Number of relevant chunks to retrieve (default: 5)
        return_sources: Whether to include sources in response (default: True)
    """
    question: str
    n_results: Optional[int] = 5
    return_sources: Optional[bool] = True


class QueryResponse(BaseModel):
    """
    Response model for query endpoint.
    
    Attributes:
        answer: Generated answer from LLM
        num_sources: Number of sources used
        sources: List of source chunks (optional)
    """
    answer: str
    num_sources: int
    sources: Optional[List[Dict]] = None


class UploadResponse(BaseModel):
    """
    Response model for upload endpoint.
    
    Attributes:
        message: Success message
        file_name: Name of uploaded file
        num_chunks: Number of chunks created
        num_embeddings: Number of embeddings generated
    """
    message: str
    file_name: str
    num_chunks: int
    num_embeddings: int


class StatsResponse(BaseModel):
    """
    Response model for stats endpoint.
    
    Attributes:
        total_documents: Total chunks in database
        collection_name: Name of the collection
    """
    total_documents: int
    collection_name: str


# Initialize FastAPI app
app = FastAPI(
    title="RAG Application API",
    description="REST API for Retrieval Augmented Generation with Azure OpenAI",
    version="1.0.0",
    docs_url="/docs",  # Swagger UI
    redoc_url="/redoc"  # ReDoc alternative
)

# Add CORS middleware to allow requests from Streamlit
# CORS (Cross-Origin Resource Sharing) allows the browser to make requests
# from the Streamlit app (different port) to the FastAPI server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG engine
# This is created once when the server starts and reused for all requests
rag_engine = RAGEngine(
    api_key=settings.AZURE_OPENAI_API_KEY,
    endpoint=settings.AZURE_OPENAI_ENDPOINT,
    chroma_db_path=settings.CHROMA_DB_PATH,
    embedding_model=settings.EMBEDDING_MODEL,
    llm_model=settings.LLM_MODEL,
    timeout=settings.API_TIMEOUT
)


@app.get("/")
async def root():
    """
    Root endpoint - provides basic API information.
    
    Returns:
        Welcome message and API documentation links
    """
    return {
        "message": "Welcome to RAG Application API",
        "documentation": "/docs",
        "health_check": "/health"
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Used by monitoring systems to verify the service is running.
    Returns basic system information.
    
    Returns:
        Status and configuration info
    """
    return {
        "status": "healthy",
        "embedding_model": settings.EMBEDDING_MODEL,
        "llm_model": settings.LLM_MODEL
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and index a document.
    
    Process:
    1. Receive file upload
    2. Save to temporary location
    3. Index using RAG engine
    4. Clean up temporary file
    5. Return indexing statistics
    
    Args:
        file: Uploaded file (PDF or DOCX)
    
    Returns:
        UploadResponse with indexing statistics
    
    Raises:
        HTTPException: If file type is unsupported or indexing fails
    """
    # Validate file type
    allowed_extensions = ['.pdf', '.docx', '.doc']
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Create temporary file to store upload
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            # Read and write file content
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        # Index the document
        result = rag_engine.index_document(tmp_file_path)
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        return UploadResponse(
            message="Document indexed successfully",
            file_name=file.filename,
            num_chunks=result["num_chunks"],
            num_embeddings=result["num_embeddings"]
        )
    
    except Exception as e:
        # Clean up temporary file if it exists
        if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
        
        raise HTTPException(
            status_code=500,
            detail=f"Error indexing document: {str(e)}"
        )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Process:
    1. Receive question
    2. Generate query embedding
    3. Retrieve relevant chunks
    4. Generate answer with LLM
    5. Return answer with sources
    
    Args:
        request: QueryRequest with question and parameters
    
    Returns:
        QueryResponse with answer and sources
    
    Raises:
        HTTPException: If query fails
    """
    try:
        # Query the RAG engine
        result = rag_engine.query(
            question=request.question,
            n_results=request.n_results,
            return_sources=request.return_sources
        )
        
        return QueryResponse(**result)
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get database statistics.
    
    Returns:
        StatsResponse with collection information
    """
    try:
        stats = rag_engine.get_collection_stats()
        return StatsResponse(**stats)
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error fetching stats: {str(e)}"
        )


@app.delete("/clear")
async def clear_database():
    """
    Clear all indexed documents from the database.
    
    WARNING: This permanently deletes all data!
    
    Returns:
        Success message
    
    Raises:
        HTTPException: If clearing fails
    """
    try:
        rag_engine.clear_database()
        return {"message": "Database cleared successfully"}
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error clearing database: {str(e)}"
        )


# Run the application
if __name__ == "__main__":
    import uvicorn
    
    # Start the FastAPI server
    # uvicorn is an ASGI server that runs FastAPI applications
    uvicorn.run(
        app,
        host=settings.FASTAPI_HOST,
        port=settings.FASTAPI_PORT,
        log_level="info"
    )
