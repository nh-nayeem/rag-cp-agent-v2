from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import os


class QdrantRetriever:
    def __init__(self):
        """Initialize Qdrant client in embedded mode and ensure collection exists."""
        self.db_path = "./data/db/qdrant"
        self.collection_name = "cp_chunks"
        self.vector_size = 384
        self.distance = "Cosine"
        
        # Create directory if it doesn't exist
        os.makedirs(self.db_path, exist_ok=True)
        
        # Initialize Qdrant client in embedded mode
        self.client = QdrantClient(path=self.db_path)
        
        # Ensure collection exists
        if not self.client.collection_exists(self.collection_name):
            self.create_collection()
    
    def create_collection(self):
        """Create a new collection with specified configuration."""
        # Drop collection if it exists
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        
        # Create new collection
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE
            )
        )
    
    def add_embeddings(self, vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        """Insert points into Qdrant with vectors and payloads."""
        points = []
        for i, (vector, payload) in enumerate(zip(vectors, payloads)):
            point = PointStruct(
                id=i,
                vector=vector,
                payload=payload
            )
            points.append(point)
        
        # Batch insert points
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
    
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Perform similarity search on Qdrant and return payloads."""
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k
        )
        
        # Extract payloads from search results
        results = []
        
        for point in search_result.points:
            results.append(point.payload)
        
        return results
    
    def count(self) -> int:
        """Return number of stored points in the collection."""
        collection_info = self.client.get_collection(self.collection_name)
        return collection_info.points_count