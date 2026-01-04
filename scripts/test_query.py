from app.embedder import Embedder
from app.retriever import QdrantRetriever


def test_query():
    """Test the retriever + embedding pipeline."""
    print("Testing RAG Query Pipeline")
    print("=" * 40)
    
    # Initialize components
    print("Initializing embedder...")
    embedder = Embedder()
    
    print("Initializing retriever...")
    retriever = QdrantRetriever()
    
    # Check if database has data
    count = retriever.count()
    print(f"Database contains {count} chunks")
    
    if count == 0:
        print("Database is empty. Please run build_db.py first.")
        return
    
    # Get user query
    print("\nEnter your search query:")
    query = input("> ").strip()
    
    if not query:
        print("Empty query. Exiting.")
        return
    
    print(f"\nProcessing query: '{query}'")
    
    # Embed query
    print("Embedding query...")
    query_vector = embedder.embed(query)
    
    # Search for similar chunks
    print("Searching for similar chunks...")
    results = retriever.search(query_vector, top_k=5)
    
    # Display results
    print(f"\nFound {len(results)} results:")
    print("=" * 50)
    
    for i, result in enumerate(results):
        chunk_id = result.get("chunk_id", "N/A")
        chunk_text = result.get("text", "")
        
        # Truncate text for display
        display_text = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
        
        print(f"\nResult {i+1}:")
        print(f"  Chunk ID: {chunk_id}")
        print(f"  Text: {display_text}")
    
    print("\n" + "=" * 50)
    print("Query completed.")


if __name__ == "__main__":
    test_query()