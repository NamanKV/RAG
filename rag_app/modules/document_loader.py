"""
Document Loader Module
=======================

This module handles loading and parsing documents from various file formats.

Supported Formats:
------------------
1. PDF: Using PyPDF2 library
2. Word (DOCX): Using python-docx library

Key Concepts:
-------------
1. Document Chunking: Large documents are split into smaller chunks to:
   - Fit within model context windows
   - Improve retrieval accuracy (smaller, focused chunks)
   - Enable more precise semantic search

2. Text Extraction: Different file formats require different parsing methods:
   - PDF: Extract text page by page
   - DOCX: Extract text paragraph by paragraph

3. Metadata: Each chunk includes metadata (source file, page/paragraph number)
   to help with tracing back to original content.

How it works:
-------------
1. Load document using appropriate library
2. Extract text content
3. Split into manageable chunks (with overlap to preserve context)
4. Return chunks with metadata
"""

import os
from typing import List, Dict
from pathlib import Path
import PyPDF2
from docx import Document


class DocumentChunk:
    """
    Represents a chunk of text from a document.
    
    Attributes:
        text: The actual text content
        metadata: Dictionary containing source file, page/paragraph, etc.
    """
    
    def __init__(self, text: str, metadata: Dict[str, any]):
        self.text = text
        self.metadata = metadata
    
    def __repr__(self):
        return f"DocumentChunk(text='{self.text[:50]}...', metadata={self.metadata})"


class DocumentLoader:
    """
    Handles loading and chunking of documents from various file formats.
    
    The loader supports PDF and Word documents, extracting text and splitting
    it into manageable chunks for embedding and retrieval.
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the document loader.
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
                          (helps preserve context at chunk boundaries)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_pdf(self, file_path: str) -> List[DocumentChunk]:
        """
        Load and parse a PDF document.
        
        Process:
        1. Open PDF file using PyPDF2
        2. Extract text from each page
        3. Combine all pages into single text
        4. Split into chunks
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of DocumentChunk objects
            
        Raises:
            FileNotFoundError: If file doesn't exist
            Exception: If PDF cannot be read
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            chunks = []
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # Extract text from each page
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    
                    if text.strip():  # Only process non-empty pages
                        # Split page text into chunks
                        page_chunks = self._split_text(text)
                        
                        # Create DocumentChunk objects with metadata
                        for i, chunk_text in enumerate(page_chunks):
                            chunk = DocumentChunk(
                                text=chunk_text,
                                metadata={
                                    "source": os.path.basename(file_path),
                                    "page": page_num + 1,
                                    "chunk": i,
                                    "file_type": "pdf"
                                }
                            )
                            chunks.append(chunk)
            
            return chunks
        
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")
    
    def load_docx(self, file_path: str) -> List[DocumentChunk]:
        """
        Load and parse a Word (DOCX) document.
        
        Process:
        1. Open DOCX file using python-docx
        2. Extract text from each paragraph
        3. Combine paragraphs into single text
        4. Split into chunks
        
        Args:
            file_path: Path to the DOCX file
            
        Returns:
            List of DocumentChunk objects
            
        Raises:
            FileNotFoundError: If file doesn't exist
            Exception: If DOCX cannot be read
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            doc = Document(file_path)
            
            # Extract all paragraphs
            paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
            full_text = "\n\n".join(paragraphs)
            
            # Split into chunks
            chunk_texts = self._split_text(full_text)
            
            # Create DocumentChunk objects
            chunks = []
            for i, chunk_text in enumerate(chunk_texts):
                chunk = DocumentChunk(
                    text=chunk_text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "chunk": i,
                        "file_type": "docx"
                    }
                )
                chunks.append(chunk)
            
            return chunks
        
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")
    
    def load_document(self, file_path: str) -> List[DocumentChunk]:
        """
        Load a document, automatically detecting the file type.
        
        This is the main entry point for loading documents. It determines
        the file type and calls the appropriate loader method.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of DocumentChunk objects
            
        Raises:
            ValueError: If file type is not supported
        """
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            return self.load_pdf(file_path)
        elif file_extension in ['.docx', '.doc']:
            return self.load_docx(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
    
    def _split_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap.
        
        Why overlap?
        - Prevents losing context at chunk boundaries
        - Ensures semantic continuity between chunks
        - Improves retrieval quality
        
        Algorithm:
        1. Start at beginning of text
        2. Take chunk_size characters
        3. Move forward by (chunk_size - chunk_overlap) characters
        4. Repeat until end of text
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # Calculate end position
            end = start + self.chunk_size
            
            # Extract chunk
            chunk = text[start:end]
            
            # Only add non-empty chunks
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Move to next chunk with overlap
            start += self.chunk_size - self.chunk_overlap
        
        return chunks


# Example usage function for testing
def example_usage():
    """
    Example demonstrating how to use the DocumentLoader.
    
    This function shows the basic workflow:
    1. Create a loader
    2. Load a document
    3. Access chunks and their metadata
    """
    loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
    
    # Load a PDF
    # chunks = loader.load_document("path/to/document.pdf")
    
    # Access chunk data
    # for chunk in chunks:
    #     print(f"Text: {chunk.text[:100]}...")
    #     print(f"Metadata: {chunk.metadata}")
    
    pass


if __name__ == "__main__":
    example_usage()
