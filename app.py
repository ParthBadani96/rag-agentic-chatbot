import streamlit as st
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama
from qdrant_client import QdrantClient

# ==== Config ====
QDRANT_URL = "https://a54aaca7-1f0f-44b9-a0c7-74c1ce955237.us-east4-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.ARx-zy41JpNN9oGj1AyBbfV9QFaMTmNNedDHaX3moaQ"
COLLECTION = "agentic_rag_index"
LLAMA_MODEL_PATH = r"C:\Users\Parth Badani\OneDrive\Documents\RAG Framework Project\Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"

# ==== LOAD MODELS ====
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource(show_spinner="Loading Llama 3...")
def load_llama():
    return Llama(model_path=LLAMA_MODEL_PATH, n_ctx=512)

@st.cache_resource(show_spinner="Connecting to Qdrant...")
def load_qdrant():
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

embedder = load_embedder()
llm = load_llama()
client = load_qdrant()

# ==== DOCS FORMATTER ====
def format_docs(docs):
    out = []
    for doc in docs:
        meta = doc.payload
        if meta.get("source") == "pdf":
            tag = f'[📄 {meta.get("filename", "PDF")}]'
        else:
            tag = f'[🌐 {meta.get("url", "Web")} ]'
        out.append(f"{tag}\n{meta['content']}\n")
    return "\n---\n".join(out)

# ==== SEARCH + RANK ====
def search(text: str, top_k: int = 5):
    query_embedding = embedder.encode([text])[0]
    search_result = client.search(
        collection_name=COLLECTION,
        query_vector=query_embedding,
        query_filter=None,
        limit=top_k
    )
    return search_result

def rag_qa(query, top_k=3):
    docs = search(query, top_k=top_k)
    context = format_docs(docs)
    prompt = f"""You are a helpful assistant. Use only the provided context to answer.
Context:
{context}
Question: {query}
Answer:"""
    output = llm(prompt, max_tokens=128)
    return output['choices'][0]['text'].strip()

# ==== Streamlit UI ====
st.title("Agentic RAG Chatbot (PDFs + Web, Llama 3)")
user_query = st.text_input("Ask a question about your financial docs or web data:")
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []
if user_query:
    with st.spinner('Thinking...'):
        rag_response = rag_qa(user_query, top_k=3)
        st.session_state['chat_history'].append((user_query, rag_response))
for q, a in reversed(st.session_state['chat_history']):
    st.markdown(f"**You:** {q}")
    st.markdown(f"**Bot:** {a}")
