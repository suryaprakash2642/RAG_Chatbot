import os
import fitz  # PyMuPDF
from docx import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from dotenv import load_dotenv
from langchain_community.chat_models import AzureChatOpenAI
import pickle

# Constants
INDEX_FILE = "faiss_index.bin"
TEXTS_FILE = "texts.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"
DOCS_FOLDER = "docs"

# ===== File Loading =====
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    return "\n".join([page.get_text() for page in doc])

def extract_text_from_docx(docx_path):
    doc = Document(docx_path)
    return "\n".join([para.text for para in doc.paragraphs])

def load_files_from_folder(folder_path):
    all_texts = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if filename.lower().endswith(".pdf"):
            text = extract_text_from_pdf(filepath)
        elif filename.lower().endswith(".docx"):
            text = extract_text_from_docx(filepath)
        else:
            continue
        all_texts.append(text)
    return "\n".join(all_texts)

# ===== Chunking =====
def chunk_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.create_documents([text])

# ===== Embedding =====
def embed_chunks(chunks, model):
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts)
    return embeddings, texts

def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index

def save_index(index, texts):
    faiss.write_index(index, INDEX_FILE)
    with open(TEXTS_FILE, "wb") as f:
        pickle.dump(texts, f)

def load_index():
    index = faiss.read_index(INDEX_FILE)
    with open(TEXTS_FILE, "rb") as f:
        texts = pickle.load(f)
    return index, texts

# ===== Retrieval =====
def retrieve_relevant_chunks(query, index, texts, model, top_k=3):
    query_embedding = model.encode([query])
    D, I = index.search(np.array(query_embedding), top_k)
    return [texts[i] for i in I[0]]

# ===== GPT Answer with Memory =====
def generate_answer_with_gpt(query, context, llm, history):
    # Build conversation history for context
    conversation_history = ""
    for turn in history:
        conversation_history += f"User: {turn['user']}\nAssistant: {turn['bot']}\n"
    
    prompt = f"""
You are a helpful assistant. Use the conversation history and the document context to answer the question.

Conversation history:
{conversation_history}

Document context:
{context}

User question: {query}
Answer:
"""
    response = llm.invoke(prompt)
    return response.content if hasattr(response, 'content') else str(response)

# ===== Backend Helper =====
def load_llm():
    load_dotenv()
    azure_api_key = os.getenv("AZURE_OPENAI_API_KEY")
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    azure_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

    if not (azure_api_key and azure_endpoint and azure_deployment):
        raise ValueError("Missing Azure OpenAI credentials.")

    return AzureChatOpenAI(
        openai_api_key=azure_api_key,
        azure_endpoint=azure_endpoint,
        deployment_name=azure_deployment,
        openai_api_version=azure_api_version
    )

def build_index_from_docs():
    full_text = load_files_from_folder(DOCS_FOLDER)
    chunks = chunk_text(full_text)
    model = SentenceTransformer(MODEL_NAME)
    embeddings, texts = embed_chunks(chunks, model)
    index = build_faiss_index(np.array(embeddings))
    save_index(index, texts)
    return index, texts, model
