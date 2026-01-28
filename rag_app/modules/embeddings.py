"""
Embeddings Module
==================

This module handles text embedding generation using Azure OpenAI API.

What are Embeddings?
--------------------
Embeddings are numerical representations (vectors) of text that capture semantic meaning.
Similar texts have similar vectors, enabling semantic search and similarity comparison.

Key Concepts:
-------------
1. Vector Representation: Text is converted to a fixed-size array of numbers
   - Example: "Hello world" → [0.12, -0.34, 0.56, ..., 0.23] (1536 dimensions for ada-002)

2. Semantic Similarity: Similar meanings produce similar vectors
   - "car" and "automobile" will have similar embeddings
   - "car" and "pizza" will have very different embeddings

3. Azure OpenAI Embedding Model (text-embedding-ada-002):
   - Produces 1536-dimensional vectors
   - Optimized for semantic search and retrieval tasks
   - High quality embeddings for various use cases

How it works:
-------------
1. Send text to Azure OpenAI API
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
from typing import List
from openai import AzureOpenAI


class EmbeddingGenerator:
    """
    Generates text embeddings using Azure OpenAI API.
    
    This class provides a simple interface for converting text into
    numerical vectors that can be used for semantic search and similarity
    comparison.
    """
    
    def __init__(self, api_key: str, endpoint: str, model_name: str = "text-embedding-ada-002", timeout: int = 180):
        """
        Initialize the embedding generator.
        
        Args:
            api_key: Azure OpenAI API key
            endpoint: Azure OpenAI endpoint URL
            model_name: Name of the embedding model deployment
            timeout: Timeout in seconds for API calls (default: 180)
        
        Raises:
            ValueError: If API key or endpoint is not provided
        """
        if not api_key:
            raise ValueError("Azure OpenAI API key is required")
        if not endpoint:
            raise ValueError("Azure OpenAI endpoint is required")
        
        # Create Azure OpenAI client
        self.client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-02-01",
            azure_endpoint=endpoint,
            timeout=timeout
        )
        
        self.model_name = model_name
        self.timeout = timeout
        
        print(f"Initialized EmbeddingGenerator with Azure OpenAI model: {model_name} (timeout: {timeout}s)")
    
    def generate_embedding(self, text: str, max_retries: int = 3) -> List[float]:
        """
        Generate an embedding vector for a single text using Azure OpenAI.
        
        Args:
            text: Text to embed
            max_retries: Maximum number of retry attempts (default: 3)
        
        Returns:
            List of floats representing the embedding vector (1536 dimensions for ada-002)
        
        Raises:
            Exception: If API call fails after all retries
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        last_error = None
        for attempt in range(max_retries):
            try:
                # Call Azure OpenAI API to generate embedding
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=text
                )
                
                # Extract the embedding vector
                embedding = response.data[0].embedding
                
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
                embedding = self.generate_embedding(text)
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
        
        This is a convenience method that generates embeddings optimized for search queries.
        
        Args:
            query: Search query text
        
        Returns:
            Embedding vector for the query
        """
        return self.generate_embedding(query)
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embedding vectors.
        
        For text-embedding-ada-002, this is always 1536.
        Useful for initializing vector databases or checking compatibility.
        
        Returns:
            Dimension of embedding vectors (1536)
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
