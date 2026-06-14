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

## Architecture Design

![Architecture Diagram](arch.png)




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


---

## Explanation of the Automation Pipeline

1. **PDF Ingestion** — liteparse converts the uploaded PDF to plain markdown text
2. **Content Boundary Detection** — Scans for the enactment clause (`BE it enacted by Parliament`) to skip tables of contents and preamble
3. **Chapter Splitting** — Regex (`CHAPTER I`, `CHAPTER 1`, etc.) splits the document into chapter objects with number, title, and raw text
4. **Section Chunking** — Within each chapter, regex section markers (`2.`, `3A.`) split content into individual section chunks
5. **Context Augmentation** — Each chunk is prefixed with `[Act: name | Chapter N: title | Section N]` so the embedding model understands provenance
6. **Embedding** — `BAAI/bge-base-en-v1.5` encodes each augmented chunk into a 768-dimensional normalized vector
7. **Vector Storage** — Chunks + embeddings + metadata are stored in ChromaDB (HNSW index, cosine distance)
8. **Knowledge Card Generation** — Chapter 1 text is sent to OpenRouter (`gpt-oss-20b:free`) which returns a structured JSON card (one-liner, summary, key rights, provisions, penalties, beneficiaries)
9. **Audio Generation** — gTTS converts the summary + one-liner into an MP3 file
10. **RAG Q&A** — User query is embedded, top-5 chunks are retrieved from ChromaDB, and OpenRouter generates an answer citing Act/Chapter/Section

## Challenges Faced

**Empty penalty fields in knowledge cards** — The knowledge card generator currently only sends Chapter 1 (Preliminary) of each act to the LLM. Preliminary chapters contain definitions and scope, not penalties. As a result, the `important_penalties` field is often empty even though the act contains penalty provisions in later chapters. A fix would require aggregating content from all chapters before card generation.

## Future Improvements

- **Better UI** — The Streamlit frontend could be enhanced with richer card layouts, collapsible sections, dark mode, mobile responsiveness, and a more polished audio player with playback speed controls and seek bar.
- **Better summary generation** — Currently only Chapter 1 is used. Sending all chapters (or a smart subset) via Map-Reduce or hierarchical summarization would produce more complete summaries while staying within token limits.
