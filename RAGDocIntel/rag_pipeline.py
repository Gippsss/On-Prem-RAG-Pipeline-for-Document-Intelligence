from typing import List, Dict, Tuple
from langchain_core.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch


class RAGPipeline:
    """Retrieval-Augmented Generation pipeline for document Q&A."""
    
    def __init__(self, vector_store, model_name: str = "google/flan-t5-small"):
        """
        Initialize the RAG pipeline.
        
        Args:
            vector_store: VectorStore instance for retrieval
            model_name: Name of the HuggingFace model for generation
        """
        self.vector_store = vector_store
        self.model_name = model_name
        self.llm = None
        self.llm_error = None
        self._initialize_llm()
    
    def _initialize_llm(self):
        """Initialize the local LLM for inference."""
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
            
            pipe = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_length=512,
                temperature=0.7,
                top_p=0.95,
                repetition_penalty=1.15
            )
            
            self.llm = HuggingFacePipeline(pipeline=pipe)
            self.llm_error = None
            
        except Exception as e:
            error_msg = f"Error initializing LLM: {str(e)}"
            print(error_msg)
            self.llm = None
            self.llm_error = error_msg
    
    def retrieve_context(self, query: str, top_k: int = 5) -> Tuple[List[str], List[Dict]]:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: The user's question
            top_k: Number of chunks to retrieve
            
        Returns:
            Tuple of (context_texts, metadata_list)
        """
        results = self.vector_store.search(query, top_k=top_k)
        
        contexts = []
        metadata_list = []
        
        for text, metadata, distance in results:
            contexts.append(text)
            metadata_list.append({
                **metadata,
                'relevance_score': float(distance)
            })
        
        return contexts, metadata_list
    
    def generate_answer(self, query: str, top_k: int = 5) -> Dict:
        """
        Generate an answer using RAG.
        
        Args:
            query: The user's question
            top_k: Number of chunks to retrieve for context
            
        Returns:
            Dictionary containing answer, context, and metadata
        """
        contexts, metadata_list = self.retrieve_context(query, top_k)
        
        if not contexts:
            return {
                'answer': "I couldn't find any relevant information in the documents to answer your question.",
                'contexts': [],
                'metadata': [],
                'query': query
            }
        
        combined_context = "\n\n".join([f"[Source {i+1}]: {ctx}" for i, ctx in enumerate(contexts)])
        
        if self.llm is None:
            answer = self._generate_simple_answer(query, contexts)
        else:
            answer = self._generate_llm_answer(query, combined_context)
        
        return {
            'answer': answer,
            'contexts': contexts,
            'metadata': metadata_list,
            'query': query
        }
    
    def _generate_llm_answer(self, query: str, context: str) -> str:
        """Generate answer using the LLM."""
        prompt_template = """Based on the following context from documents, answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        try:
            chain = LLMChain(llm=self.llm, prompt=prompt)
            answer = chain.run(context=context, question=query)
            return answer.strip()
        except Exception as e:
            print(f"Error generating answer: {str(e)}")
            return self._generate_simple_answer(query, context.split("\n\n"))
    
    def _generate_simple_answer(self, query: str, contexts: List[str]) -> str:
        """Generate a simple extractive answer without LLM."""
        if not contexts:
            return "No relevant information found."
        
        answer = "Based on the retrieved documents:\n\n"
        for i, ctx in enumerate(contexts[:3], 1):
            snippet = ctx[:300] + "..." if len(ctx) > 300 else ctx
            answer += f"{i}. {snippet}\n\n"
        
        return answer.strip()
