# Gemini RAG Chat Application

A cost-effective and powerful RAG (Retrieval-Augmented Generation) chat application built with Streamlit, LlamaIndex, and Google's Gemini models. This application allows users to upload PDF documents and interact with them using Local Embeddings (for unlimited document processing) and Gemini 2.5/3.0 (for high-quality generation).

## Features

- 📄 PDF Document Upload & Preview: Drag-and-drop interface with built-in PDF viewer.
- 💬 Interactive Chat Interface: Clean UI for chatting with your documents.
- ⚡ Powered by Google Gemini: Support for Gemini 2.5 Flash, Gemini 2.5 Pro, and Gemini 3.0 Flash.
- 🏠 Local Embeddings: Uses `BAAI/bge-small-en-v1.5` running locally on your machine.
  - Benefit: Zero API costs for processing documents.
  - Benefit: No "Rate Limit Exceeded" errors when uploading large PDFs.
- 🔍 Advanced RAG: Built on LlamaIndex for robust document indexing and retrieval.
- 💭 Reasoning Display: Support for viewing the model's thinking process (if applicable).

## Prerequisites

- Python 3.10+
- [Google AI Studio](https://aistudio.google.com/) API Key

## Installation

1. Clone the repository

```bash
git clone https://github.com/solankivedant10/rag-resume-analyzer
cd rag_apps/gemini_rag

```

2. Install the required packages:

```bash
# Using pip
pip install -r requirements.txt

```

3. Set up your environment variables:
Create a `.env` file in the project root and add your Google API key:

```env
GOOGLE_API_KEY=your_api_key_here

```

## Usage

1. Run the Streamlit application:

```bash
python -m streamlit run main.py

```

2. Open your web browser and navigate to the provided local URL (typically http://localhost:8501)
3. Upload a PDF document using the sidebar.
(Note: The first time you run this, it will download the embedding model ~130MB automatically)
4. Start chatting with your document!

## Features in Detail

### Document Processing

 Local Indexing: Documents are processed using HuggingFace embeddings on your local CPU/GPU.
 Unlimited Uploads: Since embeddings are local, you are not restricted by API rate limits during the upload phase.
 Real-time Preview: Immediate visual confirmation of your uploaded file.

### Model Options

 Generative Models (Cloud):
 `Gemini 2.5 Flash` (Default: Fast & Efficient)
 `Gemini 2.5 Pro` (Complex Reasoning)
 `Gemini 3.0 Flash` (Next-Gen Speed)


 Embedding Model (Local):
 `BAAI/bge-small-en-v1.5` (State-of-the-art open source embedding)



## Architecture

The application uses a hybrid architecture for maximum efficiency:

 Frontend: Streamlit
 Orchestration: LlamaIndex
 Embeddings: HuggingFace `sentence-transformers` (Local execution)
 LLM: Google Gemini API (Cloud execution)

## Contributing

Feel free to submit issues and enhancement requests!
