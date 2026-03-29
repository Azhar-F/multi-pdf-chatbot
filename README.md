# 📚 Multi-PDF AI Chatbot — Day 1 of #30DaysOfAI

Chat across multiple PDF documents simultaneously using RAG, LangChain, and Groq. Ask questions that span multiple files — the AI tells you exactly which document and page the answer came from.

## What's new vs a basic RAG chatbot

| Feature | Basic RAG | This Project |
|---|---|---|
| Number of PDFs | 1 | Multiple at once |
| Memory | No | Full conversation memory |
| Source tracking | Page number only | File name + page number |
| Chain type | RetrievalQA | ConversationalRetrievalChain |

## How it works

```
Multiple PDFs → Load all → Chunk all → Embed all → Single FAISS Index
                                                           ↓
User Question → Embed → Search across ALL docs → Top 4 chunks → Groq LLM → Answer + Sources
```

## Tech Stack

| Tool | Purpose |
|---|---|
| LangChain | RAG pipeline + memory |
| FAISS | Vector similarity search |
| HuggingFace Sentence Transformers | Free embeddings |
| Groq API (Llama 3.3) | Free LLM inference |
| Streamlit | Web UI |

## Setup

```bash
git clone https://github.com/Azhar-F/multi-pdf-chatbot.git
cd multi-pdf-chatbot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your Groq API key to .env
streamlit run app.py
```

## Author

**Muhammad Azhar Farooq** — AI Engineer
- GitHub: github.com/Azhar-F
- LinkedIn: linkedin.com/in/muhammad-azhar-farooq-627822227
