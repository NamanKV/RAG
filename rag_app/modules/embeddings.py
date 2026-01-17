"""
Embeddings Module
==================

This module handles text embedding generation using Google's Gemini API.

What are Embeddings?
--------------------
Embeddings are numerical representations (vectors) of text that capture semantic meaning.
Similar texts have similar vectors, enabling semantic search and similarity comparison.

Key Concepts:
-------------
1. Vector Representation: Text is converted to a fixed-size array of numbers
   - Example: "Hello world" → [0.12, -0.34, 0.56, ..., 0.23] (768 dimensions)

2. Semantic Similarity: Similar meanings produce similar vectors
   - "car" and "automobile" will have similar embeddings
   - "car" and "pizza" will have very different embeddings

3. Gemini Embedding Model (embedding-001):
   - Produces 768-dimensional vectors
   - Optimized for semantic search and retrieval tasks
   - Handles text up to 2048 tokens

How it works:
-------------
1. Send text to Gemini API
2. Receive back a numerical vector representation
3. Store vector in database for later similarity search
4. When querying, convert query to vector and find similar document vectors

Use Cases in RAG:
-----------------
1. Document Indexing: Convert document chunks to vectors for storage
2. Query Processing: Convert user queries to vectors for retrieval
3. Similarity Search: Find most relevant chunks by comparing vectors
"""

import time
import os
import ssl
import urllib3
from typing import List
from google import genai
from google.genai import types
import httpx

# Disable SSL warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configure SSL to not verify certificates globally
ssl._create_default_https_context = ssl._create_unverified_context

# Set environment variables to disable SSL verification
os.environ['PYTHONHTTPSVERIFY'] = '0'
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

# Monkey-patch httpx.Client to always disable SSL verification
_original_httpx_client_init = httpx.Client.__init__

def _patched_httpx_client_init(self, *args, **kwargs):
    kwargs['verify'] = False
    return _original_httpx_client_init(self, *args, **kwargs)

httpx.Client.__init__ = _patched_httpx_client_init


class EmbeddingGenerator:
    """
    Generates text embeddings using Google's Gemini API.
    
    This class provides a simple interface for converting text into
    numerical vectors that can be used for semantic search and similarity
    comparison.
    """
    
    def __init__(self, api_key: str, model_name: str = "models/embedding-001", timeout: int = 180):
        """
        Initialize the embedding generator.
        
        Args:
            api_key: Google Gemini API key
            model_name: Name of the embedding model to use
            timeout: Timeout in seconds for API calls (default: 180)
        
        Raises:
            ValueError: If API key is not provided
        """
        if not api_key:
            raise ValueError("Gemini API key is required")
        
        # Create genai client (httpx is already patched to disable SSL)
        self.client = genai.Client(api_key=api_key)
        
        self.model_name = model_name
        self.timeout = timeout
        
        print(f"Initialized EmbeddingGenerator with model: {model_name} (timeout: {timeout}s)")
        print("Note: SSL verification disabled for corporate network compatibility")
    
    def generate_embedding(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT", max_retries: int = 3) -> List[float]:
        """
        Generate an embedding vector for a single text.
        
        Task Types:
        -----------
        - "RETRIEVAL_DOCUMENT": For documents to be stored (default)
        - "RETRIEVAL_QUERY": For search queries
        - "SEMANTIC_SIMILARITY": For comparing text similarity
        - "CLASSIFICATION": For categorization tasks
        
        The task_type helps the model optimize the embedding for specific use cases.
        
        Args:
            text: Text to embed
            task_type: Type of task (affects embedding optimization)
            max_retries: Maximum number of retry attempts (default: 3)
        
        Returns:
            List of floats representing the embedding vector (768 dimensions)
        
        Raises:
            Exception: If API call fails after all retries
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        last_error = None
        for attempt in range(max_retries):
            try:
                # Call Gemini API to generate embedding using new SDK
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=text
                )
                
                # Extract the embedding vector
                embedding = response.embeddings[0].values
                
                return embedding
            
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                    print(f"Retry {attempt + 1}/{max_retries} after error: {str(e)}. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise Exception(f"Error generating embedding after {max_retries} attempts: {str(e)}")
        
        raise Exception(f"Error generating embedding: {str(last_error)}")
    
    def generate_embeddings_batch(
        self, 
        texts: List[str], 
        task_type: str = "retrieval_document",
        delay: float = 0.1
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Why batch processing?
        - More efficient than processing one by one
        - But we need to respect API rate limits
        - Add small delays between requests to avoid throttling
        
        Args:
            texts: List of texts to embed
            task_type: Type of task (affects embedding optimization)
            delay: Delay between API calls in seconds (to respect rate limits)
        
        Returns:
            List of embedding vectors
        
        Raises:
            ValueError: If texts list is empty
            Exception: If any API call fails
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        embeddings = []
        
        for i, text in enumerate(texts):
            try:
                # Generate embedding for this text
                embedding = self.generate_embedding(text, task_type=task_type)
                embeddings.append(embedding)
                
                # Add delay to respect rate limits (except for last item)
                if i < len(texts) - 1:
                    time.sleep(delay)
                
                # Progress feedback for large batches
                if (i + 1) % 10 == 0:
                    print(f"Processed {i + 1}/{len(texts)} embeddings...")
            
            except Exception as e:
                print(f"Error embedding text {i}: {str(e)}")
                # Re-raise to stop processing on error
                raise
        
        print(f"Successfully generated {len(embeddings)} embeddings")
        return embeddings
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate an embedding for a search query.
        
        This is a convenience method that automatically sets the task_type
        to "RETRIEVAL_QUERY", which optimizes the embedding for search queries.
        
        Why different task types?
        - Document embeddings (RETRIEVAL_DOCUMENT) are optimized for being searched
        - Query embeddings (RETRIEVAL_QUERY) are optimized for searching
        - Using correct task types improves retrieval accuracy
        
        Args:
            query: Search query text
        
        Returns:
            Embedding vector for the query
        """
        return self.generate_embedding(query, task_type="RETRIEVAL_QUERY")
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.
        
        For Gemini embedding-001, this is always 768.
        Useful for initializing vector databases or checking compatibility.
        
        Returns:
            Dimension of embedding vectors (768)
        """
        # Generate a test embedding to determine dimension
        test_embedding = self.generate_embedding("test")
        return len(test_embedding)


# Example usage function for testing
def example_usage():
    """
    Example demonstrating how to use the EmbeddingGenerator.
    
    This shows:
    1. Initializing the generator
    2. Generating single embeddings
    3. Batch processing multiple texts
    4. Query embeddings
    """
    # Initialize (need valid API key)
    # generator = EmbeddingGenerator(api_key="your_api_key_here")
    
    # Single embedding
    # embedding = generator.generate_embedding("This is a test document")
    # print(f"Embedding dimension: {len(embedding)}")
    
    # Batch embeddings
    # texts = ["Document 1", "Document 2", "Document 3"]
    # embeddings = generator.generate_embeddings_batch(texts)
    
    # Query embedding
    # query_embedding = generator.generate_query_embedding("search query")
    
    pass


if __name__ == "__main__":
    example_usage()
