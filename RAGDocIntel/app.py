import streamlit as st
import os
import tempfile
from document_processor import DocumentProcessor
from vector_store import VectorStore
from rag_pipeline import RAGPipeline
from advanced_chunking import AdvancedChunking
from collection_manager import CollectionManager

st.set_page_config(
    page_title="On-Prem RAG Pipeline",
    page_icon="📚",
    layout="wide"
)

VECTOR_STORE_DIR = "vector_store"
UPLOAD_DIR = "uploaded_documents"
COLLECTIONS_DIR = "collections"

os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(COLLECTIONS_DIR, exist_ok=True)


@st.cache_resource
def initialize_vector_store(collection_name: str = "default"):
    """Initialize or load the vector store for a specific collection."""
    if 'collection_manager' in st.session_state:
        collection_mgr = st.session_state.collection_manager
        
        if collection_name not in [c['name'] for c in collection_mgr.list_collections()]:
            collection_mgr.create_collection(collection_name, f"Auto-created collection: {collection_name}")
        
        collection_dir = collection_mgr.get_collection_path(collection_name)
    else:
        collection_dir = VECTOR_STORE_DIR
    
    vs = VectorStore(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(os.path.join(collection_dir, 'config.pkl')):
        try:
            vs.load(collection_dir)
        except Exception as e:
            st.warning(f"Could not load vector store for {collection_name}: {e}")
            vs.create_index()
    else:
        vs.create_index()
    
    return vs


@st.cache_resource
def initialize_rag_pipeline(_vector_store):
    """Initialize the RAG pipeline."""
    return RAGPipeline(_vector_store, model_name="google/flan-t5-small")


def save_uploaded_file(uploaded_file):
    """Save uploaded file to disk."""
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def process_document(file_path, file_name, file_type, vector_store, chunk_size, overlap, chunking_strategy="basic", save_dir=None):
    """Process and index a document."""
    try:
        text = DocumentProcessor.extract_text(file_path, file_type)
        
        if not text.strip():
            return False, "No text could be extracted from the document."
        
        if chunking_strategy == "recursive":
            chunks = AdvancedChunking.recursive_split(text, chunk_size=chunk_size, overlap=overlap)
        elif chunking_strategy == "semantic":
            chunks = AdvancedChunking.semantic_split(text, chunk_size=chunk_size, overlap=overlap)
        elif chunking_strategy == "hybrid":
            chunks = AdvancedChunking.hybrid_split(text, chunk_size=chunk_size, overlap=overlap)
        else:
            chunks = DocumentProcessor.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        
        if not chunks:
            return False, "No chunks were created from the document."
        
        vector_store.add_documents(chunks, file_name)
        
        save_path = save_dir if save_dir else VECTOR_STORE_DIR
        vector_store.save(save_path)
        
        return True, f"Successfully processed {len(chunks)} chunks from {file_name} using {chunking_strategy} strategy"
    
    except Exception as e:
        return False, f"Error processing document: {str(e)}"


def main():
    st.title("📚 On-Prem RAG Pipeline for Document Intelligence")
    st.markdown("**Secure Enterprise Document Q&A with FAISS + LangChain**")
    
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    
    if 'query_cache' not in st.session_state:
        st.session_state.query_cache = {}
    
    if 'selected_collection' not in st.session_state:
        st.session_state.selected_collection = "default"
    
    if 'collection_manager' not in st.session_state:
        st.session_state.collection_manager = CollectionManager(COLLECTIONS_DIR)
    
    collection_mgr = st.session_state.collection_manager
    
    if st.session_state.selected_collection not in [c['name'] for c in collection_mgr.list_collections()]:
        if st.session_state.selected_collection == "default":
            collection_mgr.create_collection("default", "Default knowledge base")
    
    vector_store = initialize_vector_store(st.session_state.selected_collection)
    rag_pipeline = initialize_rag_pipeline(vector_store)
    
    collection_path = collection_mgr.get_collection_path(st.session_state.selected_collection)
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📄 Document Upload", "💬 Q&A Interface", "📊 Knowledge Base Stats", "📜 Conversation History", "🗂️ Collections"])
    
    with tab1:
        st.header("Document Ingestion")
        st.markdown("Upload documents to build your knowledge base. Supported formats: PDF, DOCX, TXT, XLSX, PPTX")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_files = st.file_uploader(
                "Choose documents to upload",
                type=['pdf', 'docx', 'txt', 'xlsx', 'xls', 'pptx', 'ppt'],
                accept_multiple_files=True,
                help="Upload PDF, DOCX, or TXT files to add to the knowledge base"
            )
        
        with col2:
            st.subheader("Chunking Configuration")
            
            chunking_strategy = st.selectbox(
                "Chunking Strategy",
                options=["basic", "recursive", "semantic", "hybrid"],
                index=0,
                help="Select the text chunking strategy"
            )
            
            chunk_size = st.slider(
                "Chunk Size (characters)",
                min_value=200,
                max_value=1500,
                value=500,
                step=100,
                help="Size of text chunks for indexing"
            )
            
            overlap = st.slider(
                "Overlap (characters)",
                min_value=0,
                max_value=200,
                value=50,
                step=10,
                help="Overlap between consecutive chunks"
            )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total_files = len(uploaded_files)
                successful = 0
                failed = 0
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    file_path = save_uploaded_file(uploaded_file)
                    file_type = uploaded_file.name.split('.')[-1].lower()
                    
                    success, message = process_document(
                        file_path, 
                        uploaded_file.name, 
                        file_type,
                        vector_store,
                        chunk_size,
                        overlap,
                        chunking_strategy,
                        save_dir=collection_path
                    )
                    
                    if success:
                        successful += 1
                        st.success(message)
                    else:
                        failed += 1
                        st.error(message)
                    
                    progress_bar.progress((idx + 1) / total_files)
                
                status_text.text("Processing complete!")
                st.info(f"✅ Successful: {successful} | ❌ Failed: {failed}")
                
                st.session_state.query_cache = {}
                st.cache_resource.clear()
    
    with tab2:
        st.header("Question & Answer")
        st.markdown("Ask questions about your indexed documents")
        
        stats = vector_store.get_stats()
        
        if rag_pipeline.llm_error:
            st.warning(f"⚠️ LLM initialization failed - using fallback extractive mode. Error: {rag_pipeline.llm_error}")
        elif rag_pipeline.llm is not None:
            st.info(f"✅ Local LLM loaded: {rag_pipeline.model_name}")
        
        if stats['total_chunks'] == 0:
            st.warning("⚠️ No documents indexed yet. Please upload documents first.")
        else:
            st.success(f"📚 Knowledge base contains {stats['total_chunks']} chunks from {stats['documents_count']} documents")
            
            col1, col2 = st.columns([3, 1])
            
            with col2:
                top_k = st.slider(
                    "Retrieved Chunks",
                    min_value=1,
                    max_value=10,
                    value=5,
                    help="Number of relevant chunks to retrieve"
                )
            
            query = st.text_input(
                "Enter your question:",
                placeholder="What is the main topic of the documents?",
                help="Ask any question about your uploaded documents",
                key="query_input"
            )
            
            if query:
                cache_key = f"{query}_{top_k}"
                
                if cache_key in st.session_state.query_cache:
                    st.info("⚡ Using cached result")
                    result = st.session_state.query_cache[cache_key]
                else:
                    with st.spinner("Searching documents and generating answer..."):
                        result = rag_pipeline.generate_answer(query, top_k=top_k)
                        st.session_state.query_cache[cache_key] = result
                
                import datetime
                st.session_state.conversation_history.append({
                    'timestamp': datetime.datetime.now(),
                    'query': query,
                    'answer': result['answer'],
                    'sources': len(result['contexts']),
                    'top_k': top_k
                })
                
                st.subheader("Answer")
                st.markdown(f"**{result['answer']}**")
                
                if result['contexts']:
                    st.subheader("Source Context")
                    
                    for i, (context, metadata) in enumerate(zip(result['contexts'], result['metadata']), 1):
                        with st.expander(f"📄 Source {i}: {metadata['document_name']} (Chunk {metadata['chunk_id']})"):
                            st.text(context)
                            st.caption(f"Relevance Score: {metadata['relevance_score']:.4f}")
    
    with tab3:
        st.header("Knowledge Base Statistics")
        
        stats = vector_store.get_stats()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Chunks", stats['total_chunks'])
        
        with col2:
            st.metric("Documents", stats['documents_count'])
        
        with col3:
            st.metric("Embedding Dimension", stats['dimension'])
        
        with col4:
            st.metric("Model", stats['model'].split('/')[-1])
        
        st.divider()
        
        st.subheader("System Information")
        st.markdown(f"""
        - **Embedding Model**: {stats['model']}
        - **Vector Store**: FAISS (IndexFlatL2)
        - **LLM**: google/flan-t5-small (local inference)
        - **Storage Location**: `{VECTOR_STORE_DIR}`
        - **Deployment**: On-premise / Air-gapped compatible
        """)
        
        st.subheader("Indexed Documents")
        if stats['total_chunks'] > 0:
            unique_docs = {}
            for metadata in vector_store.metadata:
                doc_name = metadata['document_name']
                if doc_name not in unique_docs:
                    unique_docs[doc_name] = 0
                unique_docs[doc_name] += 1
            
            for doc_name, chunk_count in unique_docs.items():
                st.write(f"- **{doc_name}**: {chunk_count} chunks")
        else:
            st.info("No documents indexed yet.")
        
        st.divider()
        
        if st.button("Clear Knowledge Base", type="secondary"):
            if st.checkbox("I understand this will delete all indexed documents"):
                vector_store.create_index()
                vector_store.save(VECTOR_STORE_DIR)
                st.cache_resource.clear()
                st.success("Knowledge base cleared successfully!")
                st.rerun()
    
    with tab4:
        st.header("Conversation History")
        
        if not st.session_state.conversation_history:
            st.info("No conversations yet. Ask questions in the Q&A Interface tab to see them here.")
        else:
            st.markdown(f"**Total Queries**: {len(st.session_state.conversation_history)}")
            st.markdown(f"**Cache Size**: {len(st.session_state.query_cache)} cached responses")
            
            col1, col2 = st.columns([3, 1])
            
            with col2:
                if st.button("Clear History"):
                    st.session_state.conversation_history = []
                    st.success("History cleared!")
                    st.rerun()
                
                if st.button("Clear Cache"):
                    st.session_state.query_cache = {}
                    st.success("Cache cleared!")
                    st.rerun()
                
                import json
                import io
                
                if st.button("Export Session"):
                    export_data = {
                        'session_date': str(st.session_state.conversation_history[0]['timestamp'].date()) if st.session_state.conversation_history else '',
                        'total_queries': len(st.session_state.conversation_history),
                        'conversations': [
                            {
                                'timestamp': str(conv['timestamp']),
                                'query': conv['query'],
                                'answer': conv['answer'],
                                'sources_used': conv['sources'],
                                'top_k': conv['top_k']
                            }
                            for conv in st.session_state.conversation_history
                        ]
                    }
                    
                    json_str = json.dumps(export_data, indent=2)
                    st.download_button(
                        label="Download JSON",
                        data=json_str,
                        file_name=f"rag_session_{export_data['session_date']}.json",
                        mime="application/json"
                    )
            
            st.divider()
            
            for idx, conv in enumerate(reversed(st.session_state.conversation_history), 1):
                with st.expander(f"Query {len(st.session_state.conversation_history) - idx + 1}: {conv['query'][:80]}..."):
                    st.markdown(f"**Timestamp**: {conv['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                    st.markdown(f"**Question**: {conv['query']}")
                    st.markdown(f"**Answer**: {conv['answer']}")
                    st.markdown(f"**Sources Used**: {conv['sources']} | **Top-K**: {conv['top_k']}")
    
    with tab5:
        st.header("Collection Management")
        st.markdown("Manage multiple knowledge bases with isolated document collections")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Current Collections")
            
            collections = collection_mgr.list_collections()
            
            if collections:
                for coll in collections:
                    with st.expander(f"📚 {coll['name']} ({coll['document_count']} documents)"):
                        st.markdown(f"**Description**: {coll['description']}")
                        st.markdown(f"**Path**: `{coll['directory']}`")
                        
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            if st.button(f"Switch to {coll['name']}", key=f"switch_{coll['name']}"):
                                st.session_state.selected_collection = coll['name']
                                st.session_state.query_cache = {}
                                st.session_state.conversation_history = []
                                st.cache_resource.clear()
                                st.success(f"Switched to collection: {coll['name']}")
                                st.rerun()
                        
                        with col_b:
                            if coll['name'] != "default":
                                if st.button(f"Delete", key=f"delete_{coll['name']}", type="secondary"):
                                    if st.checkbox(f"Confirm delete {coll['name']}", key=f"confirm_delete_{coll['name']}"):
                                        collection_mgr.delete_collection(coll['name'])
                                        if st.session_state.selected_collection == coll['name']:
                                            st.session_state.selected_collection = "default"
                                        st.success(f"Deleted collection: {coll['name']}")
                                        st.rerun()
            else:
                st.info("No collections yet. Create your first collection below.")
        
        with col2:
            st.subheader("Create Collection")
            
            new_coll_name = st.text_input("Collection Name", placeholder="e.g., hr-docs")
            new_coll_desc = st.text_area("Description", placeholder="Optional description")
            
            if st.button("Create Collection", type="primary"):
                if new_coll_name:
                    if collection_mgr.create_collection(new_coll_name, new_coll_desc):
                        st.success(f"Created collection: {new_coll_name}")
                        st.rerun()
                    else:
                        st.error("Collection already exists!")
                else:
                    st.error("Please enter a collection name")
            
            st.divider()
            
            st.subheader("Active Collection")
            st.info(f"📁 {st.session_state.selected_collection}")
            
            st.caption("""
            **Note**: Collections allow you to maintain separate knowledge bases for different departments, 
            projects, or security levels. Each collection has its own vector index and documents.
            """)


if __name__ == "__main__":
    main()
