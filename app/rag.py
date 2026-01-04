from app.retriever import QdrantRetriever
from app.embedder import Embedder
from app.llm import generate_llm_response
from app.prompts import rag_prompt


class RAGPipeline:
    def __init__(self):
        """Initialize RAG pipeline with embedder and retriever."""
        self.embedder = Embedder()
        self.retriever = QdrantRetriever()
    
    def build_context(self, query: str, top_k: int = 5) -> str:
        """
        Build context from retrieved chunks.
        
        Args:
            query: User query string
            top_k: Number of top chunks to retrieve
            
        Returns:
            Concatenated context string from retrieved chunks
        """
        try:
            # Embed the query
            query_vector = self.embedder.embed(query)
            
            # Retrieve similar chunks
            chunks = self.retriever.search(query_vector, top_k=top_k)
            
            # Concatenate chunks into context
            context_parts = []
            for i, chunk in enumerate(chunks):
                chunk_text = chunk.get("text", "")
                context_parts.append(f"Context {i+1}: {chunk_text}")
            
            context = "\n\n".join(context_parts).strip()
            
            # Fallback if no context found
            if not context.strip():
                context = "Context not available."
            
            return context
        except Exception as e:
            print(f"Error building context: {e}")
            return "Context not available."
    
    def answer(self, query: str, history: list = None) -> str:
        """
        Generate answer using RAG pipeline.
        
        Args:
            query: User query string
            history: List of previous conversation messages
            
        Returns:
            Generated answer from LLM
        """
        try:
            # Build context from retrieved chunks
            context = self.build_context(query)
            
            # Format conversation history
            history_text = ""
            if history:
                history_parts = []
                for msg in history:
                    role = msg.get('role', 'user')
                    content = msg.get('content', '')
                    history_parts.append(f"{role.capitalize()}: {content}")
                history_text = "\n".join(history_parts)
            
            # Format the final prompt
            final_prompt = rag_prompt.format(context=context, history=history_text, query=query)

            # Generate LLM response
            response = generate_llm_response(final_prompt)
            
            return response.strip()
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "Sorry, I encountered an error while processing your query."