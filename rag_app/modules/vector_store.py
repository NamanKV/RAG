"""
Vector Store Module
====================

This module manages the ChromaDB vector database for storing and retrieving embeddings.

What is a Vector Database?
---------------------------
A vector database stores high-dimensional vectors (embeddings) and enables:
1. Efficient similarity search (find vectors close to a query vector)
2. Persistent storage of embeddings
3. Metadata filtering and management

Why ChromaDB?
-------------
- Open-source and runs locally (no cloud dependency)
- Simple API and easy to use
- Supports metadata filtering
- Good performance for small to medium datasets
- Persistent storage to disk

Key Concepts:
-------------
1. Collection: A named group of embeddings (like a table in SQL)
   - Each collection stores related documents
   - Can have multiple collections for different purposes

2. Document Storage: Each entry contains:
   - Embedding vector (the numerical representation)
   - Text content (the original text)
   - Metadata (source file, page, etc.)
   - Unique ID

3. Similarity Search: Find documents most similar to a query
   - Uses cosine similarity by default
   - Returns top-k most similar documents
   - Can filter by metadata

How it works:
-------------
1. Initialize ChromaDB with a storage path
2. Create/get a collection
3. Add documents with their embeddings
4. Query for similar documents using query embeddings
5. Retrieve results with scores and metadata
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Tuple
import uuid


class VectorStore:
    """
    Manages ChromaDB vector database operations.
    
    This class provides a clean interface for storing and retrieving
    document embeddings using ChromaDB.
    """
    
    def __init__(self, persist_directory: str, collection_name: str = "documents"):
        """
        Initialize the vector store.
        
        Args:
            persist_directory: Path where ChromaDB will store data
            collection_name: Name of the collection to use/create
        
        The persist_directory ensures all data is saved to disk and
        persists between sessions.
        """
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.Client(Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False  # Disable telemetry for privacy
        ))
        
        self.collection_name = collection_name
        
        # Get or create the collection
        # get_or_create ensures we reuse existing data if collection exists
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "RAG document embeddings"}
        )
        
        print(f"Initialized VectorStore with collection: {collection_name}")
        print(f"Storage path: {persist_directory}")
    
    def add_documents(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None
    ) -> List[str]:
        """
        Add documents to the vector store.
        
        Process:
        1. Validate inputs (texts and embeddings must match)
        2. Generate IDs if not provided
        3. Add to ChromaDB collection
        4. Data is automatically persisted to disk
        
        Args:
            texts: List of document texts
            embeddings: List of embedding vectors (one per text)
            metadatas: Optional list of metadata dicts (one per text)
            ids: Optional list of unique IDs (generated if not provided)
        
        Returns:
            List of document IDs
        
        Raises:
            ValueError: If texts and embeddings lengths don't match
        """
        if len(texts) != len(embeddings):
            raise ValueError("Number of texts must match number of embeddings")
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(len(texts))]
        
        # Prepare metadatas (use empty dicts if not provided)
        if metadatas is None:
            metadatas = [{} for _ in range(len(texts))]
        
        # Add to collection
        # ChromaDB handles batching and optimization internally
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"Added {len(texts)} documents to collection '{self.collection_name}'")
        return ids
    
    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None
    ) -> Dict[str, List]:
        """
        Query the vector store for similar documents.
        
        Similarity Search Process:
        1. Compare query embedding with all stored embeddings
        2. Calculate similarity scores (cosine similarity)
        3. Return top n_results most similar documents
        4. Apply metadata filters if provided
        
        Args:
            query_embedding: Embedding vector of the query
            n_results: Number of results to return
            where: Optional metadata filter
                   Example: {"source": "document.pdf"}
        
        Returns:
            Dictionary containing:
            - ids: List of document IDs
            - documents: List of document texts
            - metadatas: List of metadata dicts
            - distances: List of similarity scores (lower = more similar)
        
        Note: ChromaDB returns "distances" which are actually similarity scores.
        Lower values indicate higher similarity.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where
        )
        
        # Extract first result (since we only queried with one embedding)
        return {
            'ids': results['ids'][0] if results['ids'] else [],
            'documents': results['documents'][0] if results['documents'] else [],
            'metadatas': results['metadatas'][0] if results['metadatas'] else [],
            'distances': results['distances'][0] if results['distances'] else []
        }
    
    def query_with_scores(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None
    ) -> List[Tuple[str, Dict, float]]:
        """
        Query and return results as a list of tuples.
        
        This is a convenience method that returns results in a more
        structured format: (text, metadata, similarity_score)
        
        Args:
            query_embedding: Embedding vector of the query
            n_results: Number of results to return
            where: Optional metadata filter
        
        Returns:
            List of tuples: (document_text, metadata, similarity_score)
            Sorted by similarity (most similar first)
        """
        results = self.query(query_embedding, n_results, where)
        
        # Combine results into tuples
        combined = []
        for doc, meta, dist in zip(
            results['documents'],
            results['metadatas'],
            results['distances']
        ):
            combined.append((doc, meta, dist))
        
        return combined
    
    def delete_collection(self):
        """
        Delete the entire collection.
        
        WARNING: This permanently deletes all data in the collection!
        Use with caution.
        
        Use cases:
        - Clearing old data
        - Resetting the database
        - Removing specific document sets
        """
        self.client.delete_collection(name=self.collection_name)
        print(f"Deleted collection '{self.collection_name}'")
    
    def get_collection_count(self) -> int:
        """
        Get the number of documents in the collection.
        
        Returns:
            Number of documents stored
        """
        return self.collection.count()
    
    def delete_by_ids(self, ids: List[str]):
        """
        Delete specific documents by their IDs.
        
        Args:
            ids: List of document IDs to delete
        
        Use cases:
        - Removing outdated documents
        - Deleting specific files
        - Cleaning up test data
        """
        self.collection.delete(ids=ids)
        print(f"Deleted {len(ids)} documents from collection")
    
    def update_documents(
        self,
        ids: List[str],
        texts: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict]] = None
    ):
        """
        Update existing documents.
        
        Args:
            ids: IDs of documents to update
            texts: New texts (optional)
            embeddings: New embeddings (optional)
            metadatas: New metadata (optional)
        
        Note: At least one of texts, embeddings, or metadatas must be provided.
        """
        self.collection.update(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Updated {len(ids)} documents")


# Example usage function for testing
def example_usage():
    """
    Example demonstrating how to use the VectorStore.
    
    This shows:
    1. Initializing the store
    2. Adding documents
    3. Querying for similar documents
    4. Working with results
    """
    # Initialize vector store
    # store = VectorStore(
    #     persist_directory="./chroma_db",
    #     collection_name="my_documents"
    # )
    
    # Add documents (need actual embeddings)
    # texts = ["Document 1 text", "Document 2 text"]
    # embeddings = [[0.1, 0.2, ...], [0.3, 0.4, ...]]  # From embedding model
    # metadatas = [{"source": "doc1.pdf"}, {"source": "doc2.pdf"}]
    # ids = store.add_documents(texts, embeddings, metadatas)
    
    # Query for similar documents
    # query_embedding = [0.15, 0.25, ...]  # From embedding model
    # results = store.query(query_embedding, n_results=3)
    
    # Access results
    # for doc, meta, score in zip(results['documents'], results['metadatas'], results['distances']):
    #     print(f"Document: {doc[:100]}...")
    #     print(f"Metadata: {meta}")
    #     print(f"Similarity: {score}\n")
    
    pass


if __name__ == "__main__":
    example_usage()
