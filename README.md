# LegalX AI Knowledge Centre

An AI-powered Legal Knowledge Centre that automatically processes Indian legal documents (PDFs), generates structured knowledge cards with summaries and key information, enables semantic search and RAG-based Q&A, and produces audio summaries via text-to-speech.

---

## Project Overview

The LegalX Knowledge Centre is an end-to-end automated system that:

- **Ingests PDF legal documents** (Indian Acts) through an automated pipeline
- **Splits documents** into chapters and chunks into logical sections
- **Generates knowledge cards** — one-liner, plain-language summary, key rights, important provisions, important penalties, and who-can-benefit — using an LLM
- **Indexes content** into a vector database (ChromaDB) for semantic retrieval
- **Answers legal questions** using retrieval-augmented generation (RAG)
- **Generates audio summaries** via Google Text-to-Speech (gTTS)
- **Presents everything** through an interactive Streamlit frontend

The system is designed to be fully automated — from PDF ingestion to knowledge card generation — with no hardcoded content.

---

## AI Models Used

| Model | Purpose | Provider |
|-------|---------|----------|
| `BAAI/bge-base-en-v1.5` | Text embeddings for semantic search & RAG | Sentence-Transformers (local) |
| `openai/gpt-oss-20b:free` | Knowledge card generation (JSON) & legal Q&A | OpenRouter (free tier) |
| `gTTS` | Text-to-speech audio summary generation | Google Cloud (free tier) |

---

## Technologies Used

| Category | Technology |
|----------|-----------|
| Language | Python 3.14 |
| Frontend | Streamlit |
| Vector Database | ChromaDB (persistent, cosine similarity) |
| Embeddings | Sentence-Transformers (`bge-base-en-v1.5`) |
| LLM API | OpenRouter (`gpt-oss-20b:free`) |
| PDF Parsing | liteparse |
| TTS | gTTS (Google Text-to-Speech) |
| Document Processing | Custom chapter/section splitter |

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- OpenRouter API key (free)

### Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd legalX
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your OpenRouter API key:
   ```
   OPENROUTER_API_KEY=sk-or-v1-your-key-here
   ```

### Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`.

### Pre-processing Data (Optional)

If you have new PDFs to index:
```bash
python pipeline.py path/to/your/document.pdf
```

### Available Scripts

| Script | Purpose |
|--------|---------|
| `app.py` | Streamlit frontend (main entry point) |
| `pipeline.py` | End-to-end PDF ingestion pipeline |
| `ingest.py` | Re-index existing chapter files into ChromaDB |
| `search.py` | CLI semantic search over indexed acts |
| `generate_knowledge_cards.py` | Generate knowledge card JSONs via LLM |
| `generate_audio.py` | Generate MP3 audio summaries via gTTS |
| `legal_assistant.py` | CLI RAG-based legal Q&A |
| `cleanup_posco.py` | Reset demo state by removing POSCO entries |

### Demo Reset

To reset the app to its initial state (3 demo acts only), run:
```bash
python cleanup_posco.py
```

---

<!-- 
  Architecture Design — (written by candidate)
  Explanation of the Automation Pipeline — (written by candidate)
  Challenges Faced — (written by candidate)
  Future Improvements — (written by candidate)
-->
