## Multi-Modal RAG for Document Intelligence

A Retrieval-Augmented Generation system for complex PDFs with text, tables & figures.

### Overview

This project implements a fully local Multi-Modal Retrieval-Augmented Generation (RAG) pipeline capable of answering questions from complex economic PDFs like IMF Article IV reports.

Unlike standard text-only RAG systems, this pipeline handles:

Text extraction

Table parsing

Image extraction

Vector-rendered figure OCR

Chunking and indexing

Hybrid retrieval (semantic + figure/table-aware)

Local LLM answering (Ollama – Llama 3.1)

Streamlit user interface


### Features

1. PDF Ingestion
Extracts text, tables, images, and vector graphics
Renders pages with no embedded images for OCR
OCR on all figures → makes charts searchable


2. Smart Chunking
Sliding-window text chunking
Semantic table summaries
OCR-based figure chunks with auto-detected figure IDs


3. Hybrid Retrieval
Dense embeddings (MiniLM) + FAISS
Direct matching for figure/table queries
Cross-encoder reranking


4. Local LLM Answering
Uses Llama 3.1 via Ollama
Strict context-grounded answers with page citations


5. Streamlit Dashboard
Clean, minimal UI
Ask questions
Preview retrieved chunks
See extracted images/tables


### Installation & Setup

1. Clone the Repository
git clone `https://github.com/hiayushihere/MultiModal-RAG.git`

`cd MultiModal-RAG`

3. Create a Virtual Environment

`python3 -m venv .venv`

`source .venv/bin/activate`

4. Install Requirements

`pip install -r requirements.txt`

5. Install Ollama

Download from:

➡ https://ollama.com/download

After installation, pull the model:

`ollama pull llama3.1`


5. Add Your PDF

Place your PDF inside:
data/qatar_test_doc.pdf
(or replace filename in run_pipeline.py)

6. Run the Ingestion + Indexing Pipeline

This extracts text, tables, images → creates FAISS index.
`python run_pipeline.py`
Outputs appear in:

data/ingested/

data/processed/chunks.jsonl

data/index/faiss.index

#### Run the Streamlit Application
`streamlit run src/app_streamlit.py`

A browser window will open with:

A question box

Retrieved context table

Image previews

LLM answers with page citations

<img width="1458" height="828" alt="Screenshot 2025-12-10 at 4 38 01 PM" src="https://github.com/user-attachments/assets/f20ab2a6-99b9-4b63-b71b-1d8ad8f6538d" />

