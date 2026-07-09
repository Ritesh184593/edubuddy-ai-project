---
title: EduBuddy AI
emoji: 🎓
colorFrom: indigo
colorTo: pink
sdk: streamlit
sdk_version: "1.38.0"
app_file: app.py
pinned: false
---

# 🎓 EduBuddy AI – Intelligent Learning Mentor

An AI-powered study companion that combines **Groq (Llama 3.3)** for reasoning/generation and
**Hugging Face** models for embeddings & summarization, wrapped in a **Streamlit** interface.

## ✨ Features

| Feature | Description | Tech |
|---|---|---|
| 💬 Chat Tutor | Conversational AI tutor that explains concepts step-by-step instead of just giving answers | Groq |
| 📄 Document Q&A (RAG) | Upload PDF/text notes; ask questions grounded in your own material | Hugging Face embeddings + Groq |
| 📋 Summarization | One-click summary of uploaded study material | Hugging Face (BART) |
| 📝 Quiz Generator | Auto-generates multiple-choice quizzes on any topic, with instant grading & explanations | Groq |
| 🃏 Flashcards | Auto-generates flashcards for quick revision | Groq |
| 📊 Progress Dashboard | Tracks quiz scores across sessions | Streamlit session state |

## 🏗️ Architecture

```
┌─────────────┐      ┌──────────────────┐      ┌─────────────────┐
│  Streamlit  │◄────►│   modules/        │◄────►│  Groq API  │
│     UI      │      │  groq_client.py   │      │  (chat/JSON gen) │
│             │      │  hf_tools.py      │◄────►│  HF Inference API│
│             │      │  rag.py           │      │  (embed/summary) │
└─────────────┘      └──────────────────┘      └─────────────────┘
```

**RAG pipeline:** PDF/text upload → chunk (500 words, 50-word overlap) →
embed each chunk via `sentence-transformers/all-MiniLM-L6-v2` (HF Inference API) →
store as numpy array → on query, embed the question → cosine similarity → top-3 chunks
passed as context to Groq for a grounded answer.

## 📁 Project Structure

```
edubuddy-ai/
├── app.py                  # Main Streamlit app
├── modules/
│   ├── groq_client.py      # Groq API wrapper (chat, quiz, flashcards)
│   ├── hf_tools.py         # Hugging Face wrapper (embeddings, summarization, sentiment)
│   └── rag.py              # Chunking + retrieval logic
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/<your-username>/edubuddy-ai.git
   cd edubuddy-ai
   ```

2. **Create a virtual environment & install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Set up API keys**
   ```bash
   cp .env.example .env
   ```
   Then fill in:
   - `GROQ_API_KEY` — from [console.groq.com/keys](https://console.groq.com/keys)
   - `HF_TOKEN` — from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (read access is enough)

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

## 🌐 Deployment

Deploy free on [Streamlit Community Cloud](https://streamlit.io/cloud):
1. Push this repo to GitHub.
2. Connect the repo on Streamlit Cloud.
3. Add `GROQ_API_KEY` and `HF_TOKEN` under **App settings → Secrets** in this format:
   ```toml
   GROQ_API_KEY = "your_key"
   HF_TOKEN = "your_token"
   ```

## 🛠️ Tech Stack

- **Frontend/App:** Streamlit
- **LLM (reasoning, quiz/flashcard generation):** Groq API (Llama 3.3 70B)
- **Embeddings & Summarization:** Hugging Face Inference API
- **Retrieval:** Pure NumPy cosine similarity (no external vector DB needed for this scale)
- **PDF parsing:** pypdf

## 📌 Future Improvements

- Persistent user accounts & progress storage (SQLite/Postgres)
- Multi-document knowledge base with a real vector DB (Chroma/FAISS/Pinecone)
- Voice input/output for accessibility
- Spaced-repetition scheduling for flashcards

## 📄 License

MIT
