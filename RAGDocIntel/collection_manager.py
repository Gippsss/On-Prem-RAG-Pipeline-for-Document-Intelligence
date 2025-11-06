import os
import json
from typing import Dict, List
from vector_store import VectorStore


class CollectionManager:
    """Manages multiple document collections/knowledge bases."""
    
    def __init__(self, base_dir: str = "collections"):
        """
        Initialize the collection manager.
        
        Args:
            base_dir: Base directory for storing collections
        """
        self.base_dir = base_dir
        self.config_file = os.path.join(base_dir, "collections.json")
        os.makedirs(base_dir, exist_ok=True)
        self.collections = self._load_collections()
    
    def _load_collections(self) -> Dict:
        """Load collection configuration from disk."""
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_collections(self):
        """Save collection configuration to disk."""
        with open(self.config_file, 'w') as f:
            json.dump(self.collections, f, indent=2)
    
    def create_collection(self, name: str, description: str = "") -> bool:
        """
        Create a new collection.
        
        Args:
            name: Name of the collection
            description: Optional description
            
        Returns:
            True if created successfully, False if already exists
        """
        if name in self.collections:
            return False
        
        collection_dir = os.path.join(self.base_dir, name)
        os.makedirs(collection_dir, exist_ok=True)
        
        self.collections[name] = {
            'description': description,
            'created_at': str(os.path.getctime(collection_dir)),
            'directory': collection_dir,
            'document_count': 0
        }
        
        self._save_collections()
        return True
    
    def delete_collection(self, name: str) -> bool:
        """
        Delete a collection.
        
        Args:
            name: Name of the collection
            
        Returns:
            True if deleted successfully, False if not found
        """
        if name not in self.collections:
            return False
        
        collection_dir = self.collections[name]['directory']
        
        import shutil
        if os.path.exists(collection_dir):
            shutil.rmtree(collection_dir)
        
        del self.collections[name]
        self._save_collections()
        return True
    
    def list_collections(self) -> List[Dict]:
        """
        List all collections.
        
        Returns:
            List of collection information dictionaries
        """
        result = []
        for name, info in self.collections.items():
            result.append({
                'name': name,
                'description': info['description'],
                'document_count': info['document_count'],
                'directory': info['directory']
            })
        return result
    
    def get_collection_path(self, name: str) -> str:
        """
        Get the directory path for a collection.
        
        Args:
            name: Name of the collection
            
        Returns:
            Directory path or None if not found
        """
        if name in self.collections:
            return self.collections[name]['directory']
        return None
    
    def update_collection_stats(self, name: str, document_count: int):
        """
        Update collection statistics.
        
        Args:
            name: Name of the collection
            document_count: Number of documents in the collection
        """
        if name in self.collections:
            self.collections[name]['document_count'] = document_count
            self._save_collections()
    
    def load_collection_vector_store(self, name: str, model_name: str = "all-MiniLM-L6-v2") -> VectorStore:
        """
        Load the vector store for a specific collection.
        
        Args:
            name: Name of the collection
            model_name: Embedding model name
            
        Returns:
            VectorStore instance
        """
        vs = VectorStore(model_name=model_name)
        
        collection_path = self.get_collection_path(name)
        if collection_path and os.path.exists(os.path.join(collection_path, 'config.pkl')):
            try:
                vs.load(collection_path)
            except Exception as e:
                print(f"Error loading collection {name}: {e}")
                vs.create_index()
        else:
            vs.create_index()
        
        return vs
