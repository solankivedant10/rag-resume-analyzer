import streamlit as st
import os
from llama_index.core import SimpleDirectoryReader, Settings, VectorStoreIndex
from llama_index.llms.gemini import Gemini
# CHANGE 1: Import HuggingFace for local embeddings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from dotenv import load_dotenv
import tempfile
import shutil
import base64
import io
import re

# Load environment variables
load_dotenv()

def run_rag_completion(
    documents,
    query_text: str,
    # CHANGE 2: Default to a high-quality local model
    embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    generative_model: str = "models/gemini-2.5-flash"
) -> str:
    """Run RAG completion using Gemini for generation and Local model for embeddings."""
    
    # 1. Initialize Gemini for Generating Answers (This is low volume, so Free Tier is fine)
    llm = Gemini(
        model=generative_model,
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    # 2. Initialize Local Embedding Model (Runs on your CPU/GPU, no API limits)
    # The first run will download the model (~130MB) automatically.
    embed_model = HuggingFaceEmbedding(
        model_name=embedding_model_name
    )
    
    Settings.llm = llm
    Settings.embed_model = embed_model
    
    # Create the index (This now happens locally!)
    index = VectorStoreIndex.from_documents(documents)
    response = index.as_query_engine(similarity_top_k=5).query(query_text)
    
    return str(response)

def display_pdf_preview(pdf_file):
    """Display PDF preview in the sidebar."""
    try:
        st.sidebar.subheader("PDF Preview")
        base64_pdf = base64.b64encode(pdf_file.getvalue()).decode('utf-8')
        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="500" type="application/pdf"></iframe>'
        st.sidebar.markdown(pdf_display, unsafe_allow_html=True)
        return True
    except Exception as e:
        st.sidebar.error(f"Error previewing PDF: {str(e)}")
        return False

def format_reasoning_response(thinking_content):
    """Format assistant content by removing think tags."""
    return (
        thinking_content.replace("<think>\n\n</think>", "")
        .replace("<think>", "")
        .replace("</think>", "")
    )

def display_assistant_message(content):
    """Display assistant message."""
    pattern = r"<think>(.*?)</think>"
    think_match = re.search(pattern, content, re.DOTALL)
    if think_match:
        think_content = think_match.group(0)
        response_content = content.replace(think_content, "")
        think_content = format_reasoning_response(think_content)
        with st.expander("Thinking complete!"):
            st.markdown(think_content)
        st.markdown(response_content)
    else:
        st.markdown(content)

def main():
    st.set_page_config(page_title="Gemini RAG (Unlimited)", layout="wide")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "docs_loaded" not in st.session_state:
        st.session_state.docs_loaded = False
    if "temp_dir" not in st.session_state:
        st.session_state.temp_dir = None
    if "current_pdf" not in st.session_state:
        st.session_state.current_pdf = None
    
    # Header
    col1, col2 = st.columns([4, 1])
    with col1:
        title_html = """
        <div style="display: flex; align-items: center; gap: 10px;">
            <h1 style="margin: 0;">RAG Chat with Gemini + Local Embeddings</h1>
        </div>
        """
        st.markdown(title_html, unsafe_allow_html=True)
    with col2:
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.session_state.docs_loaded = False
            if st.session_state.temp_dir:
                shutil.rmtree(st.session_state.temp_dir)
                st.session_state.temp_dir = None
            st.session_state.current_pdf = None
            st.rerun()
    
    st.caption("Powered by Google Gemini 2.5 Flash & Local BGE Embeddings")
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        generative_model = st.selectbox(
            "Generative Model",
            [
                "models/gemini-2.5-flash",
                "models/gemini-2.5-pro", 
                "models/gemini-3.0-flash" 
            ],
            index=0
        )
        
        st.divider()
        
        st.subheader("Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            accept_multiple_files=False
        )
        
        if uploaded_file is not None:
            if uploaded_file != st.session_state.current_pdf:
                st.session_state.current_pdf = uploaded_file
                try:
                    if not os.getenv("GOOGLE_API_KEY"):
                        st.error("Missing Google API key")
                        st.stop()
                    
                    if st.session_state.temp_dir:
                        shutil.rmtree(st.session_state.temp_dir)
                    st.session_state.temp_dir = tempfile.mkdtemp()
                    
                    file_path = os.path.join(st.session_state.temp_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    with st.spinner("Loading PDF and Indexing (Locally)..."):
                        documents = SimpleDirectoryReader(st.session_state.temp_dir).load_data()
                        st.session_state.docs_loaded = True
                        st.session_state.documents = documents
                        st.success("✓ PDF loaded successfully (No API Quota Used!)")
                        display_pdf_preview(uploaded_file)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Chat Loop
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                display_assistant_message(message["content"])
            else:
                st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask about your PDF..."):
        if not st.session_state.docs_loaded:
            st.error("Please upload a PDF first")
            st.stop()
        
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = run_rag_completion(
                        st.session_state.documents,
                        prompt,
                        "BAAI/bge-small-en-v1.5",
                        generative_model
                    )
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    display_assistant_message(response)
                except Exception as e:
                    st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()