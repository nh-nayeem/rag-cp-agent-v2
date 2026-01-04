import json
import os
import glob
from typing import List, Dict, Any

from app.chunker import TextChunker


def clean_text(text: str) -> str:
    """Clean text by removing empty lines and normalizing spaces."""
    # Remove extra whitespace and normalize spaces
    lines = text.split('\n')
    cleaned_lines = []
    
    for line in lines:
        line = line.strip()
        if line:  # Skip empty lines
            cleaned_lines.append(line)
    
    # Join with single spaces and normalize multiple spaces
    cleaned_text = ' '.join(cleaned_lines)
    cleaned_text = ' '.join(cleaned_text.split())  # Normalize multiple spaces
    
    return cleaned_text


def load_raw_texts(raw_dir: str) -> List[str]:
    """Load all .txt files from raw directory."""
    txt_files = glob.glob(os.path.join(raw_dir, "*.txt"))
    
    if not txt_files:
        print(f"No .txt files found in {raw_dir}")
        return []
    
    texts = []
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r', encoding='utf-8') as f:
                text = f.read()
                cleaned_text = clean_text(text)
                if cleaned_text.strip():
                    texts.append(cleaned_text)
                    print(f"Loaded and cleaned: {os.path.basename(txt_file)}")
        except Exception as e:
            print(f"Error reading {txt_file}: {e}")
    
    return texts


def save_chunks(chunks: List[str], output_file: str):
    """Save chunks to JSON file with incremental IDs."""
    chunks_data = []
    for i, chunk in enumerate(chunks):
        chunk_data = {
            "id": i,
            "text": chunk
        }
        chunks_data.append(chunk_data)
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)


def ingest_documents():
    """Main ingestion process."""
    # Configuration
    raw_dir = "./data/raw/"
    output_file = "./data/processed/chunks.json"
    
    print("Starting document ingestion...")
    
    # Load raw texts
    print(f"Loading texts from {raw_dir}")
    texts = load_raw_texts(raw_dir)
    
    if not texts:
        print("No valid texts found. Exiting.")
        return
    
    print(f"Loaded {len(texts)} documents")
    
    # Initialize chunker
    chunker = TextChunker(chunk_size=350, chunk_overlap=100)
    
    # Chunk all texts
    print("Chunking documents...")
    chunks = chunker.chunk_list(texts)
    
    print(f"Generated {len(chunks)} chunks")
    
    # Save chunks
    print(f"Saving chunks to {output_file}")
    save_chunks(chunks, output_file)
    
    print("Ingestion completed successfully!")
    print(f"Total chunks: {len(chunks)}")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    ingest_documents()