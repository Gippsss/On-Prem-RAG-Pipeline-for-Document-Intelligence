import os
import pickle
from typing import List, Dict, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


class VectorStore:
    """Manages FAISS vector store for document embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the vector store with an embedding model.
        
        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model_name = model_name
        self.embedding_model = SentenceTransformer(model_name)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = None
        self.documents = []
        self.metadata = []
    
    def create_index(self):
        """Create a new FAISS index."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents = []
        self.metadata = []
    
    def add_documents(self, chunks: List[Dict], document_name: str):
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of text chunks with metadata
            document_name: Name of the source document
        """
        if self.index is None:
            self.create_index()
        
        texts = [chunk['text'] for chunk in chunks]
        
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        
        self.index.add(embeddings)
        
        for i, chunk in enumerate(chunks):
            self.documents.append(chunk['text'])
            self.metadata.append({
                'document_name': document_name,
                'chunk_id': chunk['chunk_id'],
                'start_pos': chunk.get('start_pos', 0),
                'end_pos': chunk.get('end_pos', 0)
            })
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, Dict, float]]:
        """
        Search for similar documents.
        
        Args:
            query: The search query
            top_k: Number of top results to return
            
        Returns:
            List of tuples (document_text, metadata, distance)
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        query_embedding = self.embedding_model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')
        
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                results.append((
                    self.documents[idx],
                    self.metadata[idx],
                    float(dist)
                ))
        
        return results
    
    def save(self, directory: str):
        """Save the vector store to disk."""
        os.makedirs(directory, exist_ok=True)
        
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(directory, 'faiss_index.bin'))
        
        with open(os.path.join(directory, 'documents.pkl'), 'wb') as f:
            pickle.dump(self.documents, f)
        
        with open(os.path.join(directory, 'metadata.pkl'), 'wb') as f:
            pickle.dump(self.metadata, f)
        
        with open(os.path.join(directory, 'config.pkl'), 'wb') as f:
            pickle.dump({'model_name': self.model_name, 'dimension': self.dimension}, f)
    
    def load(self, directory: str):
        """Load the vector store from disk."""
        config_path = os.path.join(directory, 'config.pkl')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"No vector store found in {directory}")
        
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        
        self.model_name = config['model_name']
        self.dimension = config['dimension']
        
        index_path = os.path.join(directory, 'faiss_index.bin')
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        
        with open(os.path.join(directory, 'documents.pkl'), 'rb') as f:
            self.documents = pickle.load(f)
        
        with open(os.path.join(directory, 'metadata.pkl'), 'rb') as f:
            self.metadata = pickle.load(f)
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store."""
        return {
            'total_chunks': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'model': self.model_name,
            'documents_count': len(set(m['document_name'] for m in self.metadata))
        }
