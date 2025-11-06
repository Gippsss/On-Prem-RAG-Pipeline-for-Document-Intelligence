from typing import List, Dict
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter


class AdvancedChunking:
    """Advanced text chunking strategies for better retrieval."""
    
    @staticmethod
    def recursive_split(text: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
        """
        Recursive character-based text splitting.
        Tries to split on paragraphs, then sentences, then words.
        
        Args:
            text: The text to chunk
            chunk_size: Maximum chunk size
            overlap: Overlap between chunks
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks_text = splitter.split_text(text)
        
        chunks = []
        pos = 0
        for i, chunk_text in enumerate(chunks_text):
            if chunk_text.strip():
                chunks.append({
                    'text': chunk_text.strip(),
                    'chunk_id': i,
                    'start_pos': pos,
                    'end_pos': pos + len(chunk_text)
                })
                pos += len(chunk_text)
        
        return chunks
    
    @staticmethod
    def semantic_split(text: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
        """
        Semantic text splitting that preserves meaning.
        Tries to keep related content together.
        
        Args:
            text: The text to chunk
            chunk_size: Target chunk size
            overlap: Overlap between chunks
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        chunk_id = 0
        start_pos = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            if len(current_chunk) + len(paragraph) <= chunk_size:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk:
                    chunks.append({
                        'text': current_chunk.strip(),
                        'chunk_id': chunk_id,
                        'start_pos': start_pos,
                        'end_pos': start_pos + len(current_chunk)
                    })
                    chunk_id += 1
                    
                    if overlap > 0:
                        overlap_text = current_chunk[-overlap:]
                        current_chunk = overlap_text + paragraph + "\n\n"
                    else:
                        current_chunk = paragraph + "\n\n"
                    
                    start_pos += len(current_chunk) - overlap
                else:
                    current_chunk = paragraph + "\n\n"
        
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'chunk_id': chunk_id,
                'start_pos': start_pos,
                'end_pos': start_pos + len(current_chunk)
            })
        
        return chunks
    
    @staticmethod
    def sentence_split(text: str, sentences_per_chunk: int = 5, overlap_sentences: int = 1) -> List[Dict]:
        """
        Split text by sentences.
        
        Args:
            text: The text to chunk
            sentences_per_chunk: Number of sentences per chunk
            overlap_sentences: Number of sentences to overlap
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        sentence_endings = re.compile(r'[.!?]\s+')
        sentences = sentence_endings.split(text)
        
        chunks = []
        chunk_id = 0
        pos = 0
        
        for i in range(0, len(sentences), sentences_per_chunk - overlap_sentences):
            chunk_sentences = sentences[i:i + sentences_per_chunk]
            chunk_text = '. '.join(chunk_sentences)
            
            if chunk_text.strip():
                chunks.append({
                    'text': chunk_text.strip(),
                    'chunk_id': chunk_id,
                    'start_pos': pos,
                    'end_pos': pos + len(chunk_text)
                })
                chunk_id += 1
                pos += len(chunk_text)
            
            if i + sentences_per_chunk >= len(sentences):
                break
        
        return chunks
    
    @staticmethod
    def hybrid_split(text: str, chunk_size: int = 500, overlap: int = 50, min_chunk_size: int = 100) -> List[Dict]:
        """
        Hybrid splitting combining semantic and character-based approaches.
        
        Args:
            text: The text to chunk
            chunk_size: Maximum chunk size
            overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        semantic_chunks = AdvancedChunking.semantic_split(text, chunk_size, overlap)
        
        final_chunks = []
        for chunk in semantic_chunks:
            if len(chunk['text']) < min_chunk_size and final_chunks:
                last_chunk = final_chunks[-1]
                last_chunk['text'] += "\n\n" + chunk['text']
                last_chunk['end_pos'] = chunk['end_pos']
            else:
                final_chunks.append(chunk)
        
        for i, chunk in enumerate(final_chunks):
            chunk['chunk_id'] = i
        
        return final_chunks
