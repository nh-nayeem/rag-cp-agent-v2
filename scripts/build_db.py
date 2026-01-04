import json
import os
from typing import List, Dict, Any

from app.retriever import QdrantRetriever
from app.embedder import Embedder


def load_chunks(chunks_file: str) -> List[Dict[str, Any]]:
    """Load chunks from JSON file."""
    if not os.path.exists(chunks_file):
        raise FileNotFoundError(f"Chunks file not found: {chunks_file}")
    
    with open(chunks_file, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    return chunks


def build_vector_database():
    """Build vector database from chunks."""
    # Configuration
    chunks_file = "./data/processed/chunks.json"
    db_folder = "./data/db/qdrant"
    
    print("Starting vector database build...")
    
    try:
        # Load chunks
        print(f"Loading chunks from {chunks_file}")
        chunks = load_chunks(chunks_file)
        print(f"Loaded {len(chunks)} chunks")
        
        # Initialize embedder
        print("Initializing embedder...")
        embedder = Embedder()
        
        # Extract text from chunks
        texts = [chunk["text"] for chunk in chunks]
        
        # Embed chunks
        print("Embedding chunks...")
        vectors = embedder.embed(texts)
        print(f"Generated {len(vectors)} embeddings")
        
        # Prepare payloads
        payloads = []
        for i, chunk in enumerate(chunks):
            payload = {
                "text": chunk["text"],
                "chunk_id": chunk.get("id", i)
            }
            payloads.append(payload)
        
        # Initialize retriever and create fresh collection
        print("Initializing Qdrant retriever...")
        retriever = QdrantRetriever()
        retriever.create_collection()
        
        # Add embeddings to database
        print("Adding embeddings to database...")
        retriever.add_embeddings(vectors, payloads)
        
        # Verify insertion
        count = retriever.count()
        print(f"Successfully inserted {count} items into the database")
        
        print("Vector database build completed!")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure the chunks file exists at ./data/processed/chunks.json")
    except Exception as e:
        print(f"Error during database build: {e}")


if __name__ == "__main__":
    build_vector_database()