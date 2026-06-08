import os
import numpy as np
import pandas as pd
import faiss
import streamlit as st
from datetime import datetime
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
from google import genai
from openai import OpenAI

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
# Tạo thư mục Dataset cùng cấp với app.py
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

FAISS_INDEX_PATH = os.path.join(DATASET_DIR, "index.faiss")
METADATA_PATH = os.path.join(DATASET_DIR, "metadata.parquet")

EMBEDDING_MODEL = "gemini-embedding-2"
CHAT_MODEL = "poolside/laguna-xs.2:free"
#CHAT_MODEL = "google/gemini-2.5-flash"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# ==========================================
# API KEYS
# ==========================================
def get_gemini_key():
    return st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")

def get_openrouter_key():
    return st.secrets.get("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY")

# ==========================================
# LOAD / SAVE KNOWLEDGE BASE
# ==========================================
@st.cache_resource
def load_knowledge_base():
    try:
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
            index = faiss.read_index(FAISS_INDEX_PATH)
            metadata = pd.read_parquet(METADATA_PATH)
            st.success(f"✅ Đã load Knowledge Base: {len(metadata):,} chunks")
            return index, metadata
        else:
            # Tạo mới
            index = faiss.IndexFlatL2(768)
            metadata = pd.DataFrame(columns=["id", "filename", "title", "text_context", "upload_time"])
            return index, metadata
    except Exception as e:
        st.error(f"Lỗi load KB: {e}")
        return faiss.IndexFlatL2(768), pd.DataFrame()

def save_knowledge_base(index, metadata):
    try:
        faiss.write_index(index, FAISS_INDEX_PATH)
        metadata.to_parquet(METADATA_PATH, index=False)
        return True
    except Exception as e:
        st.error(f"Lỗi lưu KB: {e}")
        return False

# ==========================================
# ĐỌC FILE
# ==========================================
def read_file(file):
    filename = file.name.lower()
    if filename.endswith('.pdf'):
        reader = PdfReader(file)
        text = "\n\n".join([p.extract_text() or "" for p in reader.pages])
        return text, "PDF"
    elif filename.endswith('.docx'):
        doc = Document(file)
        text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        return text, "Word"
    else:
        return file.read().decode('utf-8', errors='ignore'), "Text"

def chunk_text(text: str):
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = ' '.join(words[i:i + CHUNK_SIZE])
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks

# ==========================================
# EMBEDDING (Gemini)
# ==========================================
def get_embedding(text: str, gemini_key: str):
    client = genai.Client(api_key=gemini_key)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=[text],
        config={"output_dimensionality": 768}
    )
    return np.array([response.embeddings[0].values], dtype='float32')

# ==========================================
# MAIN APP
# ==========================================
def main():
    st.set_page_config(page_title="RAG Persistent", page_icon="📚", layout="wide")
    st.title("📚 RAG Luật - Lưu Trữ Dài Hạn (Dataset Folder)")

    gemini_key = get_gemini_key()
    or_key = get_openrouter_key()

    if not gemini_key or not or_key:
        st.error("❌ Thiếu API Key. Vui lòng cấu hình trong .streamlit/secrets.toml")
        st.stop()

    index, metadata = load_knowledge_base()

    # Sidebar
    with st.sidebar:
        st.header("📤 Thêm tài liệu mới")
        uploaded_file = st.file_uploader("Chọn file (PDF, DOCX, TXT...)", 
                                       type=["pdf", "docx", "txt", "md", "html"])

        if uploaded_file and st.button("💾 Xử lý & Lưu vào Dataset"):
            with st.spinner("Đang embedding và lưu vào Dataset..."):
                content, file_type = read_file(uploaded_file)
                chunks = chunk_text(content)

                new_rows = []
                for chunk in chunks:
                    emb = get_embedding(chunk, gemini_key)
                    index.add(emb)
                    
                    new_rows.append({
                        "id": f"{uploaded_file.name}_{len(metadata) + len(new_rows)}",
                        "filename": uploaded_file.name,
                        "title": uploaded_file.name,
                        "text_context": chunk,
                        "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })

                if new_rows:
                    new_df = pd.DataFrame(new_rows)
                    metadata = pd.concat([metadata, new_df], ignore_index=True)
                    
                    if save_knowledge_base(index, metadata):
                        st.success(f"✅ Đã thêm {len(new_rows)} chunks từ file: **{uploaded_file.name}**")
                    else:
                        st.error("❌ Lưu thất bại")

    # Chat Area
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if query := st.chat_input("Hỏi về tài liệu trong Dataset..."):
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Đang tìm kiếm trong Dataset..."):
                try:
                    query_emb = get_embedding(query, gemini_key)
                    distances, indices = index.search(query_emb, k=6)

                    context_chunks = [metadata.iloc[i]["text_context"] for i in indices[0] if i < len(metadata)]
                    
                    # Gọi OpenRouter
                    or_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=or_key)
                    response = or_client.chat.completions.create(
                        model=CHAT_MODEL,
                        messages=[
                            {"role": "system", "content": "Bạn là chuyên gia pháp luật Việt Nam. Trả lời chính xác dựa trên ngữ cảnh."},
                            {"role": "user", "content": f"Ngữ cảnh:\n{'---'.join(context_chunks)}\n\nCâu hỏi: {query}"}
                        ],
                        temperature=0.3,
                        max_tokens=2048
                    )
                    answer = response.choices[0].message.content
                    
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                    with st.expander("📚 Nguồn tham chiếu"):
                        for i, chunk in enumerate(context_chunks):
                            st.caption(f"**{i+1}.** {chunk[:600]}...")

                except Exception as e:
                    st.error(f"Lỗi: {str(e)}")

if __name__ == "__main__":
    main()