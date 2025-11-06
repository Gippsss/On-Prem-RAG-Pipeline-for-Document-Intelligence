# 🏢 On-Prem RAG Pipeline for Document Intelligence

## 🧠 Overview
This project implements a **Retrieval-Augmented Generation (RAG) pipeline** designed for **on-premise (air-gapped) enterprise environments**.  
It enables secure and context-aware document question-answering by integrating **FAISS vector search**, **LangChain orchestration**, and **Mistral-7B inference**, ensuring **data confidentiality and compliance** with internal security policies.

---

## 🔒 Key Highlights
- **🏢 Air-Gapped Deployment:** Fully offline operation — no external API calls, ensuring zero data leakage.  
- **📘 Enterprise Document Q&A:** Extracts and answers questions from internal PDFs, contracts, and reports.  
- **⚙️ FAISS + LangChain Integration:** FAISS powers high-speed vector similarity search, while LangChain orchestrates retrieval and LLM reasoning.  
- **🧩 Model Used:** Self-hosted **Mistral-7B Instruct** model deployed via a private API gateway.  
- **💾 Secure Embeddings:** Local embeddings generated using SentenceTransformers and persisted in FAISS for semantic retrieval.  
- **🔐 Compliance Ready:** Designed for organizations requiring strict **data privacy, auditability, and control**.  

---

## 🏗️ Architecture
User Query → Text Splitter → Embeddings → FAISS Vector Store
→ Retriever → LLM (Mistral-7B) → Contextual Answer


### Components
| Module | Description |
|---------|-------------|
| `document_loader.py` | Loads and preprocesses PDFs, DOCX, and text files. |
| `embedding_store.py` | Creates FAISS-based vector stores for document embeddings. |
| `retrieval_pipeline.py` | Handles retrieval + LLM integration using LangChain. |
| `mistral_gateway.py` | Interfaces with the on-prem Mistral-7B model. |
| `app.py` | Streamlit-based UI for interactive Q&A. |

---

## 🧩 Technologies Used
| Layer | Tools / Frameworks |
|-------|--------------------|
| Vector Search | FAISS |
| LLM Orchestration | LangChain |
| Model | Mistral-7B (self-hosted) |
| Embeddings | SentenceTransformers |
| Interface | Streamlit |
| Language | Python 3.10+ |

---

## ⚙️ Setup & Installation
```bash
# Clone this repository
git clone https://github.com/<your-username>/OnPrem-RAG-Document-Intelligence.git
cd OnPrem-RAG-Document-Intelligence

# Create virtual environment
python -m venv venv
source venv/bin/activate   # (or venv\Scripts\activate on Windows)

# Install dependencies
pip install -r requirements.txt
```
🔑 Configuration

Create a .env file with your local configuration:

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
MODEL_API_ENDPOINT=http://localhost:8000/v1/completions  # Your Mistral Gateway
VECTOR_DB_PATH=./data/faiss_index

▶️ Run the App
streamlit run app.py


🧪 Sample Use Cases
Internal policy document Q&A
Legal contract summaries
Security audit reports reasoning
Knowledge base search for enterprise support


📈 Future Enhancements
Add RAG evaluation metrics (context precision & faithfulness)
Integrate LangGraph for agentic control over retrieval
Add multi-document summarization and cross-source citation support
Migrate to vLLM or Ollama backend for higher throughput

👩‍💻 Author
Guru Preethika Sayala
AI/ML Developer | Cybersecurity & Cloud Enthusiast

🏁 License
This project is open-source and available under the MIT License.
