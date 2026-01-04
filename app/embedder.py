from sentence_transformers import SentenceTransformer
import os

# Load from local folder
EMBED_MODEL_PATH = "./models/embedding"

class Embedder:
    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(EMBED_MODEL_PATH)

    def embed(self, texts):
        """
        Input: str or list[str]
        Output: vector or list[vector]
        """
        # Handle single string input
        if isinstance(texts, str):
            texts = [texts]
        
        result = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        # Return single vector for single input, list for multiple
        return result[0] if len(texts) == 1 else result
