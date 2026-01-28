"""
Main Entry Point
================

This script demonstrates how to use the RAG application as a standalone tool.
Perfect for integrating with AI agents or using programmatically.

Usage:
------
1. As a module:
   ```python
   from rag_app.modules.rag_engine import RAGEngine
   engine = RAGEngine(api_key="...", chroma_db_path="./chroma_db")
   ```

2. As a script:
   ```bash
   python main.py
   ```

For web interfaces:
- FastAPI: python rag_app/api.py
- Streamlit: streamlit run streamlit_app.py
"""

import os
from pathlib import Path
from rag_app.modules.rag_engine import RAGEngine
from rag_app.config import settings


def main():
    """
    Example usage of the RAG engine.
    
    This demonstrates:
    1. Initializing the engine
    2. Indexing a document
    3. Querying for answers
    4. Viewing sources
    """
    print("="*70)
    print("RAG Application - Standalone Usage")
    print("="*70)
    
    # Initialize RAG engine
    print("\nInitializing RAG Engine...")
    engine = RAGEngine(
        api_key=settings.AZURE_OPENAI_API_KEY,
        endpoint=settings.AZURE_OPENAI_ENDPOINT,
        chroma_db_path=settings.CHROMA_DB_PATH,
        embedding_model=settings.EMBEDDING_MODEL,
        llm_model=settings.LLM_MODEL
    )
    
    # Example: Index a document
    print("\n" + "="*70)
    print("EXAMPLE 1: Indexing a Document")
    print("="*70)
    
    # Check if there's a sample document
    data_dir = Path("data")
    if data_dir.exists():
        pdf_files = list(data_dir.glob("*.pdf"))
        docx_files = list(data_dir.glob("*.docx"))
        
        if pdf_files or docx_files:
            sample_file = pdf_files[0] if pdf_files else docx_files[0]
            print(f"\nIndexing: {sample_file}")
            
            try:
                result = engine.index_document(str(sample_file))
                print(f"\n✓ Successfully indexed!")
                print(f"  - Chunks created: {result['num_chunks']}")
                print(f"  - Embeddings generated: {result['num_embeddings']}")
            except Exception as e:
                print(f"\n✗ Error: {str(e)}")
        else:
            print("\nNo PDF or DOCX files found in 'data' directory")
            print("Please add some documents to test indexing")
    else:
        print("\n'data' directory not found")
        print("Create 'data' folder and add PDF/DOCX files to test")
    
    # Example: Query the system
    print("\n" + "="*70)
    print("EXAMPLE 2: Querying the System")
    print("="*70)
    
    # Check if database has documents
    stats = engine.get_collection_stats()
    if stats['total_documents'] > 0:
        print(f"\nDatabase contains {stats['total_documents']} chunks")
        
        # Example query
        question = "What is the main topic of the document?"
        print(f"\nQuestion: {question}")
        
        try:
            result = engine.query(question, n_results=3)
            
            print(f"\n{'='*70}")
            print("ANSWER:")
            print(f"{'='*70}")
            print(f"\n{result['answer']}\n")
            
            print(f"{'='*70}")
            print(f"SOURCES ({result['num_sources']} retrieved):")
            print(f"{'='*70}")
            
            for i, source in enumerate(result['sources'], 1):
                print(f"\nSource {i}:")
                print(f"Text: {source['text'][:200]}...")
                print(f"Metadata: {source['metadata']}")
                print(f"Similarity Score: {source['similarity_score']:.4f}")
            
        except Exception as e:
            print(f"\n✗ Error: {str(e)}")
    else:
        print("\nDatabase is empty. Please index some documents first.")
        print("You can do this by:")
        print("1. Using the web UI (streamlit run streamlit_app.py)")
        print("2. Using the API (python rag_app/api.py)")
        print("3. Programmatically using engine.index_document()")
    
    print("\n" + "="*70)
    print("For web interfaces, run:")
    print("  - FastAPI: python rag_app/api.py")
    print("  - Streamlit: streamlit run streamlit_app.py")
    print("="*70)


if __name__ == "__main__":
    main()
