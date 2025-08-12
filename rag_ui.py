import os
import streamlit as st
from rag_chatbot import (
    build_index_from_docs,
    load_index,
    retrieve_relevant_chunks,
    generate_answer_with_gpt,
    load_llm,
    DOCS_FOLDER
)
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="RAG Chatbot", layout="centered")
st.title("📄 Azure OpenAI RAG Chatbot")

# Ensure docs folder exists
os.makedirs(DOCS_FOLDER, exist_ok=True)

# Session states
if "history" not in st.session_state:
    st.session_state.history = []

if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.texts = None
    st.session_state.model = None

if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# Load existing index if available
if st.session_state.index is None and os.path.exists("faiss_index.bin"):
    st.session_state.index, st.session_state.texts = load_index()
    st.session_state.model = SentenceTransformer("all-MiniLM-L6-v2")

# Load LLM
llm = load_llm()

# ---- File Upload Section (Top) ----
st.markdown("## 📂 Upload Documents")
uploaded_files = st.file_uploader(
    "Upload PDF or DOCX files",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if uploaded_files:
    for file in uploaded_files:
        file_path = os.path.join(DOCS_FOLDER, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
    st.success(f"✅ Uploaded {len(uploaded_files)} file(s). Building index...")
    st.session_state.index, st.session_state.texts, st.session_state.model = build_index_from_docs()

# ---- Chat Section (Bottom) ----
st.markdown("## 💬 Ask Questions")

def send_question():
    query = st.session_state.user_input.strip()
    if query and st.session_state.index is not None:
        context = "\n\n".join(
            retrieve_relevant_chunks(
                query, st.session_state.index, st.session_state.texts, st.session_state.model
            )
        )
        answer = generate_answer_with_gpt(query, context, llm, st.session_state.history)
        st.session_state.history.append({"user": query, "bot": answer})
    elif not uploaded_files and st.session_state.index is None:
        st.error("Please upload documents first.")
    st.session_state.user_input = ""  # Clear after sending

st.text_input("Type your question here...", key="user_input", on_change=send_question)

# Show conversation with spacing
if st.session_state.history:
    st.subheader("🗨 Conversation")
    for turn in st.session_state.history:
        st.markdown(f"**You:** {turn['user']}")
        st.markdown(f"**Bot:** {turn['bot']}")
        st.markdown("---")
