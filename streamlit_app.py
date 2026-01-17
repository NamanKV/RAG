"""
Streamlit UI Application
=========================

This module provides a user-friendly web interface for the RAG application.

What is Streamlit?
------------------
Streamlit is a Python framework for creating web apps without HTML/CSS/JavaScript.
Key features:
- Pure Python - no frontend knowledge needed
- Automatic UI updates (reactive)
- Built-in widgets (buttons, file uploaders, etc.)
- Fast development and prototyping

UI Components:
--------------
1. Sidebar:
   - File uploader for documents
   - Database statistics
   - Clear database button

2. Main Area:
   - Chat interface for questions
   - Display answers
   - Show source documents

How it works:
-------------
1. User uploads document via sidebar
2. Document is sent to FastAPI backend for indexing
3. User asks questions in main area
4. Questions are sent to FastAPI backend
5. Answers are displayed with sources
6. Chat history is maintained in session state
"""

import streamlit as st
import requests
from typing import Dict, List
import os


# Configuration
API_BASE_URL = "http://localhost:8000"


# Page configuration
st.set_page_config(
    page_title="RAG Application",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


def init_session_state():
    """
    Initialize Streamlit session state.
    
    Session state persists data across reruns of the app.
    This is essential for maintaining:
    - Chat history
    - Uploaded files
    - User preferences
    """
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []


def check_api_health() -> bool:
    """
    Check if the FastAPI backend is running.
    
    Returns:
        True if API is healthy, False otherwise
    """
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def upload_document(file) -> Dict:
    """
    Upload a document to the API for indexing.
    
    Args:
        file: Uploaded file object from Streamlit
    
    Returns:
        Response dictionary from API
    
    Raises:
        Exception: If upload fails
    """
    # Prepare file for upload
    files = {"file": (file.name, file.getvalue(), file.type)}
    
    # Send to API
    response = requests.post(f"{API_BASE_URL}/upload", files=files)
    
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Upload failed: {response.text}")


def query_api(question: str, n_results: int = 5) -> Dict:
    """
    Send a question to the API and get an answer.
    
    Args:
        question: User's question
        n_results: Number of relevant chunks to retrieve
    
    Returns:
        Response dictionary with answer and sources
    
    Raises:
        Exception: If query fails
    """
    payload = {
        "question": question,
        "n_results": n_results,
        "return_sources": True
    }
    
    response = requests.post(f"{API_BASE_URL}/query", json=payload)
    
    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Query failed: {response.text}")


def get_stats() -> Dict:
    """
    Get database statistics from API.
    
    Returns:
        Statistics dictionary
    """
    response = requests.get(f"{API_BASE_URL}/stats")
    
    if response.status_code == 200:
        return response.json()
    else:
        return {"total_documents": 0, "collection_name": "unknown"}


def clear_database():
    """
    Clear all documents from the database.
    
    Raises:
        Exception: If clearing fails
    """
    response = requests.delete(f"{API_BASE_URL}/clear")
    
    if response.status_code != 200:
        raise Exception(f"Clear failed: {response.text}")


def render_sidebar():
    """
    Render the sidebar with upload and database management.
    
    Sidebar contains:
    1. Document upload section
    2. Database statistics
    3. Clear database button
    """
    with st.sidebar:
        st.title("📚 Document Management")
        
        # File upload section
        st.header("Upload Documents")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "doc"],
            help="Upload PDF or Word documents to add to the knowledge base"
        )
        
        if uploaded_file is not None:
            if st.button("📤 Upload & Index", type="primary"):
                with st.spinner("Indexing document..."):
                    try:
                        result = upload_document(uploaded_file)
                        st.success(f"✅ Indexed {result['file_name']}")
                        st.info(f"Created {result['num_chunks']} chunks")
                        
                        # Add to uploaded files list
                        if uploaded_file.name not in st.session_state.uploaded_files:
                            st.session_state.uploaded_files.append(uploaded_file.name)
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
        
        st.divider()
        
        # Database statistics
        st.header("📊 Database Stats")
        try:
            stats = get_stats()
            st.metric("Total Chunks", stats["total_documents"])
            st.metric("Collection", stats["collection_name"])
            
            # Show uploaded files
            if st.session_state.uploaded_files:
                st.subheader("Uploaded Files")
                for filename in st.session_state.uploaded_files:
                    st.text(f"📄 {filename}")
        
        except Exception as e:
            st.error("Unable to fetch stats")
        
        st.divider()
        
        # Clear database button
        st.header("🗑️ Database Management")
        if st.button("Clear All Documents", type="secondary"):
            if st.session_state.get("confirm_clear", False):
                try:
                    clear_database()
                    st.session_state.uploaded_files = []
                    st.session_state.messages = []
                    st.success("✅ Database cleared!")
                    st.session_state.confirm_clear = False
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
            else:
                st.session_state.confirm_clear = True
                st.warning("⚠️ Click again to confirm deletion")


def render_main_area():
    """
    Render the main chat interface.
    
    Main area contains:
    1. Title and description
    2. Chat history
    3. Question input
    4. Answer display with sources
    """
    st.title("🤖 RAG Chat Application")
    st.markdown("""
    Ask questions about your uploaded documents. The system will find relevant 
    information and generate accurate answers with source citations.
    """)
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(message["sources"]):
                        st.markdown(f"**Source {i+1}:**")
                        st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])
                        st.caption(f"Metadata: {source['metadata']}")
                        st.caption(f"Similarity Score: {source['similarity_score']:.4f}")
                        st.divider()
    
    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Check if any documents are uploaded
        stats = get_stats()
        if stats["total_documents"] == 0:
            st.warning("⚠️ Please upload documents first!")
            return
        
        # Add user message to chat history
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(question)
        
        # Get answer from API
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = query_api(question)
                    
                    # Display answer
                    st.markdown(result["answer"])
                    
                    # Display sources
                    if result.get("sources"):
                        with st.expander("📚 View Sources"):
                            for i, source in enumerate(result["sources"]):
                                st.markdown(f"**Source {i+1}:**")
                                st.text(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])
                                st.caption(f"Metadata: {source['metadata']}")
                                st.caption(f"Similarity Score: {source['similarity_score']:.4f}")
                                st.divider()
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result.get("sources", [])
                    })
                
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


def main():
    """
    Main application entry point.
    
    Workflow:
    1. Initialize session state
    2. Check API health
    3. Render UI components
    """
    # Initialize session state
    init_session_state()
    
    # Check if API is running
    if not check_api_health():
        st.error("""
        ❌ **FastAPI Backend Not Running**
        
        Please start the FastAPI server first:
        ```
        python rag_app/api.py
        ```
        or
        ```
        uvicorn rag_app.api:app --reload
        ```
        """)
        st.stop()
    
    # Render UI components
    render_sidebar()
    render_main_area()
    
    # Footer
    st.divider()
    st.caption("Powered by Gemini AI | Built with FastAPI & Streamlit")


if __name__ == "__main__":
    main()
