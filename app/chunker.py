from typing import List


class TextChunker:
    def __init__(self, chunk_size: int = 350, chunk_overlap: int = 100):
        """Initialize TextChunker with specified chunk size and overlap."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, text: str) -> List[str]:
        """
        Split text into chunks using sliding window approach.
        Avoids splitting inside words and maintains overlap between chunks.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        if not text.strip():
            return []
        
        words = text.split()
        chunks = []
        
        # Calculate effective chunk size (accounting for spaces)
        step_size = self.chunk_size - self.chunk_overlap
        
        i = 0
        while i < len(words):
            # Get words for current chunk
            chunk_words = words[i:i + self.chunk_size]
            
            if not chunk_words:
                break
            
            # Join words back into chunk
            chunk = ' '.join(chunk_words)
            chunks.append(chunk)
            
            # Move to next position
            i += step_size
            
            # If we're near the end, ensure we don't miss remaining words
            if i + self.chunk_size >= len(words) and i < len(words):
                # Add remaining words if they haven't been included
                remaining_words = words[i:]
                if remaining_words:
                    final_chunk = ' '.join(remaining_words)
                    if final_chunk != chunks[-1]:  # Avoid duplicate
                        chunks.append(final_chunk)
                break
        
        return chunks
    
    def chunk_list(self, texts: List[str]) -> List[str]:
        """
        Apply chunking to a list of texts.
        
        Args:
            texts: List of input texts to chunk
            
        Returns:
            List of all chunks from all texts
        """
        all_chunks = []
        
        for text in texts:
            chunks = self.chunk(text)
            all_chunks.extend(chunks)
        
        return all_chunks
