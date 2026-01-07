![alt text](image-1.png)


# LangGraph RAG Chatbot (Streamlit + LangGraph)

A **thread-aware Retrieval-Augmented Generation (RAG) chatbot** built using **LangGraph**, **LangChain**, **OpenAI**, **FAISS**, and **Streamlit**. Each chat thread maintains its own conversation history and optional PDF knowledge base.

---

## ✨ Key Features

* 🧵 **Multi-threaded conversations** (UUID-based threads)
* 📄 **Upload & query PDFs per thread**
* 🔍 **Semantic search with FAISS + OpenAI embeddings**
* 🧠 **Tool-calling LLM (GPT-4o-mini)**
* 💾 **Persistent chat history using SQLite**
* ⚡ **Streaming responses in Streamlit UI**

---

## 🏗️ High-Level Architecture

```
Streamlit UI
   ↓
LangGraph State Machine
   ↓
Chat Node (LLM)
   ↓ (tool call)
RAG Tool → FAISS Retriever → PDF Chunks
   ↓
Final Answer (streamed)
```

Each `thread_id` has:

* Its own conversation state (SQLite)
* Its own FAISS retriever (in-memory)
* Its own uploaded PDF metadata

---

## 📂 Project Structure

```
.
├── final_backend.py      # LangGraph RAG backend
├── streamlit_app.py      # Streamlit UI
├── chatbot.db            # SQLite checkpointer
├── .env                  # OpenAI API key
├── README.md             # This file
```

---

## 🔐 Environment Setup

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
```

Install dependencies:

```bash
pip install -U \
  streamlit \
  langgraph \
  langchain \
  langchain-openai \
  langchain-community \
  langchain-text-splitters \
  faiss-cpu \
  python-dotenv \
  pypdf
```

---

## ▶️ Running the App

```bash
streamlit run streamlit_app.py
```

Open browser at:

```
http://localhost:8501
```

---

## 🧠 How It Works (Quick)

1. **New Chat** generates a new `thread_id`
2. **Upload PDF** → chunks → embeddings → FAISS retriever
3. User asks a question
4. LLM decides whether to call `rag_tool`
5. Relevant chunks are retrieved and injected
6. Answer is streamed to the UI

---

## 🧪 Thread Utilities

* Switch between past conversations from sidebar
* Each thread keeps its own:

  * Messages
  * Uploaded documents
  * Retrieval context

---

## ⚠️ Limitations

* FAISS indexes are **not persisted** (memory-only)
* One PDF per thread (latest is used)
* Not optimized for very large PDFs

---

## 🚀 Future Enhancements

* Persist vector stores per thread
* Multi-PDF support per conversation
* Authentication & user mapping
* Deployment with Docker / Cloud

---

## 👨‍💻 Author

**Sachin Raj**
Full Stack & GenAI Engineer

---

## 📜 License

MIT License
