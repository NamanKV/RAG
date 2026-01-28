"""
RAG Engine Module
==================

This module orchestrates the complete RAG (Retrieval Augmented Generation) pipeline.

What is RAG?
------------
RAG combines two approaches:
1. Retrieval: Find relevant information from a knowledge base
2. Generation: Use an LLM to generate answers based on retrieved information

Why RAG?
--------
1. Reduces hallucination: LLM answers based on actual documents
2. Provides sources: Can cite where information came from
3. Up-to-date information: Can use recent documents without retraining
4. Domain-specific: Can be customized with your own documents

The RAG Pipeline:
-----------------
1. Indexing Phase (done once per document):
   - Load document → Split into chunks → Generate embeddings → Store in vector DB

2. Query Phase (done for each user question):
   - User asks question → Generate query embedding → Find similar chunks
   - Combine chunks with question → Send to LLM → Return answer

Key Components:
---------------
- DocumentLoader: Loads and chunks documents
- EmbeddingGenerator: Converts text to vectors
- VectorStore: Stores and retrieves embeddings
- Azure OpenAI: Generates answers based on context

How it works:
-------------
This module ties everything together:
1. Provides methods to index documents
2. Provides methods to query with context
3. Handles the complete workflow automatically
"""

from openai import AzureOpenAI
from typing import List, Dict, Optional, Tuple
from .document_loader import DocumentLoader
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStore


class RAGEngine:
    """
    Orchestrates the complete RAG pipeline.
    
    This is the main interface for the RAG application. It combines
    document loading, embedding generation, vector storage, and LLM
    generation into a single, easy-to-use interface.
    """
    
    def __init__(
        self,
        api_key: str,
        endpoint: str,
        chroma_db_path: str,
        embedding_model: str = "text-embedding-ada-002",
        llm_model: str = "gpt-4o",
        collection_name: str = "documents",
        timeout: int = 180
    ):
        """
        Initialize the RAG engine with all required components.
        
        Args:
            api_key: Azure OpenAI API key
            endpoint: Azure OpenAI endpoint URL
            chroma_db_path: Path to ChromaDB storage
            embedding_model: Name of embedding model deployment
            llm_model: Name of LLM deployment
            collection_name: ChromaDB collection name
            timeout: Timeout in seconds for API calls (default: 180)
        """
        # Initialize all components
        self.document_loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
        self.embedding_generator = EmbeddingGenerator(api_key, endpoint, embedding_model, timeout=timeout)
        self.vector_store = VectorStore(chroma_db_path, collection_name)
        
        # Configure Azure OpenAI for LLM generation
        self.llm_client = AzureOpenAI(
            api_key=api_key,
            api_version="2024-02-01",
            azure_endpoint=endpoint,
            timeout=timeout
        )
        self.llm_model = llm_model
        
        print("RAG Engine initialized successfully")
        print(f"- Embedding Model: {embedding_model}")
        print(f"- LLM Model: {llm_model}")
        print(f"- Vector Store: {chroma_db_path}")
    
    def index_document(self, file_path: str) -> Dict[str, any]:
        """
        Index a document into the RAG system.
        
        Complete Indexing Pipeline:
        1. Load document and split into chunks
        2. Generate embeddings for each chunk
        3. Store chunks and embeddings in vector database
        
        Args:
            file_path: Path to the document (PDF or DOCX)
        
        Returns:
            Dictionary with indexing statistics:
            - num_chunks: Number of chunks created
            - num_embeddings: Number of embeddings generated
            - file_name: Name of indexed file
        
        Raises:
            Exception: If any step fails
        """
        try:
            print(f"\n{'='*60}")
            print(f"Starting document indexing: {file_path}")
            print(f"{'='*60}")
            
            # Step 1: Load and chunk document
            print("\n[Step 1/3] Loading and chunking document...")
            chunks = self.document_loader.load_document(file_path)
            print(f"✓ Created {len(chunks)} chunks")
            
            # Step 2: Generate embeddings
            print("\n[Step 2/3] Generating embeddings...")
            texts = [chunk.text for chunk in chunks]
            embeddings = self.embedding_generator.generate_embeddings_batch(texts)
            print(f"✓ Generated {len(embeddings)} embeddings")
            
            # Step 3: Store in vector database
            print("\n[Step 3/3] Storing in vector database...")
            metadatas = [chunk.metadata for chunk in chunks]
            self.vector_store.add_documents(texts, embeddings, metadatas)
            print(f"✓ Stored in collection")
            
            print(f"\n{'='*60}")
            print(f"✓ Document indexed successfully!")
            print(f"{'='*60}\n")
            
            return {
                "num_chunks": len(chunks),
                "num_embeddings": len(embeddings),
                "file_name": file_path
            }
        
        except Exception as e:
            print(f"\n✗ Error indexing document: {str(e)}")
            raise
    
    def query(
        self,
        question: str,
        n_results: int = 5,
        return_sources: bool = True
    ) -> Dict[str, any]:
        """
        Query the RAG system with a question.
        
        Complete Query Pipeline:
        1. Generate embedding for the question
        2. Retrieve most relevant chunks from vector database
        3. Construct prompt with context
        4. Generate answer using LLM
        5. Return answer with sources
        
        Args:
            question: User's question
            n_results: Number of relevant chunks to retrieve
            return_sources: Whether to return source documents
        
        Returns:
            Dictionary containing:
            - answer: Generated answer from LLM
            - sources: List of source chunks (if return_sources=True)
            - num_sources: Number of sources used
        
        Raises:
            Exception: If query fails
        """
        try:
            print(f"\n{'='*60}")
            print(f"Processing query: {question}")
            print(f"{'='*60}")
            
            # Step 1: Generate query embedding
            print("\n[Step 1/3] Generating query embedding...")
            query_embedding = self.embedding_generator.generate_query_embedding(question)
            print(f"✓ Query embedding generated")
            
            # Step 2: Retrieve relevant chunks
            print(f"\n[Step 2/3] Retrieving relevant documents (top {n_results})...")
            results = self.vector_store.query_with_scores(
                query_embedding,
                n_results=n_results
            )
            print(f"✓ Retrieved {len(results)} relevant chunks")
            
            # Extract context from results
            context_parts = []
            sources = []
            for i, (text, metadata, score) in enumerate(results):
                context_parts.append(f"[Source {i+1}] {text}")
                sources.append({
                    "text": text,
                    "metadata": metadata,
                    "similarity_score": float(score)
                })
            
            context = "\n\n".join(context_parts)
            
            # Step 3: Generate answer using LLM
            print("\n[Step 3/3] Generating answer with LLM...")
            answer = self._generate_answer(question, context)
            print(f"✓ Answer generated")
            
            print(f"\n{'='*60}")
            print(f"✓ Query completed successfully!")
            print(f"{'='*60}\n")
            
            result = {
                "answer": answer,
                "num_sources": len(sources)
            }
            
            if return_sources:
                result["sources"] = sources
            
            return result
        
        except Exception as e:
            print(f"\n✗ Error processing query: {str(e)}")
            raise
    
    def _generate_answer(self, question: str, context: str) -> str:
        """
        Generate an answer using the LLM with retrieved context.
        
        Prompt Engineering:
        - Clear instructions to use only provided context
        - Request for citing sources
        - Guidance on handling missing information
        
        Args:
            question: User's question
            context: Retrieved context from vector database
        
        Returns:
            Generated answer as string
        """
        # Construct prompt with context
        prompt = f"""You are a helpful assistant that answers questions based on the provided context.

Context (retrieved from documents):
{context}

Question: {question}

Instructions:
1. Answer the question based ONLY on the information provided in the context above
2. If the context contains relevant information, provide a comprehensive answer
3. Cite which source(s) you used (e.g., "According to Source 1...")
4. If the context doesn't contain enough information to answer the question, say so clearly
5. Do not make up information that isn't in the context

Answer:"""
        
        # Generate response using Azure OpenAI
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        
        return response.choices[0].message.content
    
    def get_collection_stats(self) -> Dict[str, any]:
        """
        Get statistics about the indexed documents.
        
        Returns:
            Dictionary with:
            - total_documents: Total number of chunks in database
            - collection_name: Name of the collection
        """
        count = self.vector_store.get_collection_count()
        return {
            "total_documents": count,
            "collection_name": self.vector_store.collection_name
        }
    
    def clear_database(self):
        """
        Clear all documents from the vector database.
        
        WARNING: This permanently deletes all indexed documents!
        """
        self.vector_store.delete_collection()
        # Recreate collection
        self.vector_store = VectorStore(
            self.vector_store.client.get_settings().persist_directory,
            self.vector_store.collection_name
        )
        print("Database cleared successfully")


def example_usage():
    """
    Example demonstrating how to use the RAG Engine.
    
    This shows the complete workflow:
    1. Initialize the engine
    2. Index documents
    3. Query for answers
    4. View sources
    """
    # Initialize RAG engine
    # engine = RAGEngine(
    #     api_key="your_gemini_api_key",
    #     chroma_db_path="./chroma_db",
    #     collection_name="my_documents"
    # )
    
    # Index a document
    # stats = engine.index_document("path/to/document.pdf")
    # print(f"Indexed {stats['num_chunks']} chunks")
    
    # Query the system
    # result = engine.query("What is the main topic of the document?")
    # print(f"Answer: {result['answer']}")
    # print(f"\nSources used: {result['num_sources']}")
    
    # View sources
    # for i, source in enumerate(result['sources']):
    #     print(f"\nSource {i+1}:")
    #     print(f"Text: {source['text'][:100]}...")
    #     print(f"Metadata: {source['metadata']}")
    #     print(f"Score: {source['similarity_score']}")
    
    pass


if __name__ == "__main__":
    example_usage()
