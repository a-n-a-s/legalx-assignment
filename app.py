"""
LegalX Knowledge Centre – Streamlit App
Demo: 3 hardcoded cards + POSCO upload + RAG Legal Assistant
"""

import json
import os
import re
import tempfile
import time
from pathlib import Path

import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from pipeline import split_into_chapters, extract_sections, find_content_boundary

st.set_page_config(page_title="LegalX Knowledge Centre", page_icon="⚖️", layout="wide")

CHROMA_DIR = Path("chroma_db")
KNOWLEDGE_DIR = Path("data/knowledge_cards")
AUDIO_DIR = Path("data/audio")
SOURCES_DIR = Path("data/sources")

HARDCODED_CARDS = [
    {"act": "gst_registration", "title": "Goods and Service Tax Registration",
     "desc": "Central Goods and Services Tax Act, 2017 — governs levy and collection of GST across India. And it also provides a framework for the registration... "},
    {"act": "consumer_project_act", "title": "Consumer Protection Act",
     "desc": "The Consumer Protection Act, 2019 — protects consumer rights and establishes redressal commissions."},
    {"act": "right_to_information_act", "title": "Right to Information Act",
     "desc": "The Right to Information Act, 2005 — empowers citizens to access information from public authorities."},
]

if "processing" not in st.session_state:
    st.session_state.processing = False
if "selected_act" not in st.session_state:
    st.session_state.selected_act = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('BAAI/bge-base-en-v1.5')


@st.cache_resource
def load_chromadb():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection("legal_acts")


@st.cache_resource
def get_openai_client():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        env_path = Path(".env")
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()
    if api_key:
        return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    return None


def load_card(act_name):
    path = KNOWLEDGE_DIR / f"{act_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_card(act_name, card):
    KNOWLEDGE_DIR.mkdir(exist_ok=True)
    path = KNOWLEDGE_DIR / f"{act_name}.json"
    path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")


def process_pdf_upload(pdf_bytes, filename):
    st.info(f"Step 1/5: Parsing PDF → Markdown")
    md_path = SOURCES_DIR / filename.replace(".pdf", ".md")
    SOURCES_DIR.mkdir(exist_ok=True)
    with open(SOURCES_DIR / filename, "wb") as f:
        f.write(pdf_bytes)

    from liteparse import LiteParse
    parser = LiteParse()
    result = parser.parse(str(SOURCES_DIR / filename))
    md_path.write_text(result.text, encoding="utf-8")
    time.sleep(0.5)

    st.info(f"Step 2/5: Splitting into chapters & sections")
    lines = result.text.split("\n")
    boundary = find_content_boundary(lines)
    content = lines[boundary:]
    chapters = split_into_chapters(content)
    section_chunks = []
    for ch in chapters:
        raw = "\n".join(ch["lines"])
        sections = extract_sections(raw)
        for sec in sections:
            section_chunks.append({
                "text": sec["text"],
                "metadata": {
                    "act": "posco",
                    "chapter": ch["number"],
                    "chapter_title": ch["title"],
                    "section": sec["number"],
                }
            })
    time.sleep(0.3)

    st.info(f"Step 3/5: Embedding {len(section_chunks)} chunks")
    model = load_embedding_model()
    collection = load_chromadb()
    texts = []
    metadatas = []
    ids = []
    for idx, chunk in enumerate(section_chunks):
        meta = chunk["metadata"]
        text = chunk["text"]
        prepend = f"[Act: {meta['act']} | Chapter {meta['chapter']}: {meta['chapter_title']} | Section {meta['section']}]"
        texts.append(f"{prepend}\n{text}")
        metadatas.append(meta)
        ids.append(f"posco_{meta['chapter']}_sec{meta['section']}_{idx}")
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        end = min(i + batch_size, len(texts))
        collection.add(
            embeddings=model.encode(texts[i:end], normalize_embeddings=True).tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
        )
    time.sleep(0.3)

    st.info(f"Step 4/5: Generating knowledge card via AI")
    act_name = "posco"
    chapter1 = next((ch for ch in chapters if ch["number"] in ("1", "I")), chapters[0])
    chapter1_text = "\n".join(chapter1["lines"])[:8000]
    chapter1_title = chapter1["title"]

    client = get_openai_client()
    system_prompt = """You are a legal knowledge assistant. Given the first chapter of an Indian legal Act, extract key information in plain language for non-legal users. Return ONLY valid JSON with this exact structure:
{
  "act": "short name",
  "title": "full official title of the Act",
  "one_liner": "one sentence (15-20 words) describing what this law does",
  "summary": "easy-to-understand summary in max 250 words",
  "key_rights": ["list of rights granted"],
  "important_provisions": ["list of key sections and what they do"],
  "important_penalties": ["list of penalties mentioned"],
  "who_can_benefit": ["list of people or entities protected"]
}"""

    user_prompt = f"Here is the first chapter ({chapter1_title}) of the {act_name}:\n\n{chapter1_text}\n\nGenerate the knowledge card JSON."
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b:free",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
    )
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rsplit("```", 1)[0].strip()
    card = json.loads(raw)
    card["source_chapter"] = chapter1_title
    save_card("posco", card)
    time.sleep(0.3)

    st.info(f"Step 5/5: Generating audio summary")
    from gtts import gTTS
    text_for_audio = f"{card.get('one_liner', '')}. {card.get('summary', '')}"
    AUDIO_DIR.mkdir(exist_ok=True)
    tts = gTTS(text=text_for_audio, lang="en", slow=False)
    tts.save(str(AUDIO_DIR / "posco.mp3"))
    time.sleep(0.3)

    st.success("POSCO processed successfully! Card, audio, and RAG index ready.")


def query_legal_assistant(question):
    model = load_embedding_model()
    collection = load_chromadb()
    client = get_openai_client()
    if not client:
        return "OpenRouter API key not configured."

    q_emb = model.encode(question, normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=[q_emb], n_results=5)

    contexts = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        doc = results["documents"][0][i]
        text = doc.split("\n", 1)[1] if "\n" in doc else doc
        contexts.append({
            "act": meta["act"],
            "chapter": meta["chapter"],
            "chapter_title": meta["chapter_title"],
            "section": meta["section"],
            "text": text.strip()[:1500],
        })

    context_block = "\n\n".join(
        f"Context {i+1}: [Act: {c['act']} | Chapter {c['chapter']}: {c['chapter_title']} | Section {c['section']}]\n{c['text']}"
        for i, c in enumerate(contexts)
    )

    system_prompt = "Answer legal questions based ONLY on the context provided. Use plain language. Cite the Act, Chapter, and Section. If unsure, say so."
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b:free",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1000,
    )

    answer = response.choices[0].message.content

    seen = set()
    sources = []
    for ctx in contexts:
        key = f"{ctx['act']} → Ch {ctx['chapter']}, Sec {ctx['section']}"
        if key not in seen:
            seen.add(key)
            sources.append(key)

    return f"{answer}\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources) if sources else answer


def render_home():
    st.title("LegalX Knowledge Centre")
    st.markdown("Your AI-powered guide to Indian laws. Browse, search, learn.")

    st.markdown("""
        <style>
        div[data-testid="column"] > div {
            height: 100%;
        }
        div[data-testid="column"] > div > div {
            height: 100%;
        }
        div[data-testid="column"] .stContainer {
            height: 100%;
            display: flex;
            flex-direction: column;
        }
        div[data-testid="column"] .stContainer > div:first-child {
            flex: 1;
            display: flex;
            flex-direction: column;
        }
        div[data-testid="column"] .stContainer p {
            flex: 1;
        }
        div[data-testid="column"] .stContainer button {
            margin-top: auto;
        }
        </style>
    """, unsafe_allow_html=True)

    cols = st.columns(3)
    for i, card in enumerate(HARDCODED_CARDS):
        with cols[i]:
            with st.container(border=True):
                st.subheader(card["title"])
                st.caption(card["desc"])
                if st.button("Read More", key=f"readmore_{i}"):
                    st.session_state.selected_act = card["act"]
                    st.rerun()

    st.divider()

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Upload a Legal Document")
        uploaded = st.file_uploader("Choose a PDF", type=["pdf"], key="pdf_uploader")
        if uploaded and uploaded.name != st.session_state.get("last_uploaded") and not st.session_state.processing:
            st.session_state.processing = True
            st.session_state.last_uploaded = uploaded.name
            with st.status("Processing document...", expanded=True) as status:
                try:
                    process_pdf_upload(uploaded.getvalue(), uploaded.name)
                    status.update(label="POSCO ready!", state="complete", expanded=False)
                except Exception as e:
                    st.error(f"Processing failed: {e}")
                    status.update(label="Failed", state="error", expanded=False)
            st.session_state.processing = False
            st.rerun()

    with col_right:
        posco_card = load_card("posco")
        if posco_card:
            st.subheader("Recently Added")
            with st.container(border=True):
                st.subheader(posco_card.get("title", "POSCO Act"))
                st.caption(posco_card.get("one_liner", ""))
                if st.button("Read More", key="readmore_posco"):
                    st.session_state.selected_act = "posco"
                    st.rerun()


def render_detail(act_name):
    card = load_card(act_name)
    if not card:
        st.error(f"No knowledge card found for {act_name}")
        if st.button("← Back to Home"):
            st.session_state.selected_act = None
            st.rerun()
        return

    st.button("← Back to Home", on_click=lambda: setattr(st.session_state, "selected_act", None))
    st.title(card.get("title", act_name))
    st.markdown(f"*{card.get('one_liner', '')}*")

    col1, col2 = st.columns([3, 1])
    with col2:
        audio_path = AUDIO_DIR / f"{act_name}.mp3"
        if audio_path.exists():
            with st.container(border=True):
                st.markdown("**🔊 Audio Summary**")
                with open(audio_path, "rb") as f:
                    audio_bytes = f.read()
                st.audio(audio_bytes, format="audio/mp3")
                st.download_button(
                    label="📥 Download MP3",
                    data=audio_bytes,
                    file_name=f"{act_name}.mp3",
                    mime="audio/mpeg",
                    use_container_width=True,
                )
        else:
            with st.container(border=True):
                st.markdown("**🔊 Audio Summary**")
                st.info("No audio available")

    with col1:
        st.divider()
        st.subheader("📝 Summary")
        st.write(card.get("summary", ""))

        st.divider()
        st.subheader("⚖️ Key Rights")
        for r in card.get("key_rights", []):
            st.markdown(f"- {r}")

        st.divider()
        st.subheader("📜 Important Provisions")
        for p in card.get("important_provisions", []):
            st.markdown(f"- {p}")

        st.divider()
        st.subheader("⚠️ Important Penalties")
        for p in card.get("important_penalties", []):
            st.markdown(f"- {p}")

        st.divider()
        st.subheader("👥 Who Can Benefit")
        for b in card.get("who_can_benefit", []):
            st.markdown(f"- {b}")


def render_legal_assistant():
    st.title("AI Legal Assistant")
    st.markdown("Ask questions about any legal act indexed in the system.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a legal question...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching..."):
                answer = query_legal_assistant(question)
            st.markdown(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()


def main():
    st.sidebar.title("⚖️ LegalX")
    mode = st.sidebar.radio("Navigate", ["Home", "AI Legal Assistant"])

    if st.session_state.selected_act:
        render_detail(st.session_state.selected_act)
    elif mode == "Home":
        render_home()
    elif mode == "AI Legal Assistant":
        render_legal_assistant()


if __name__ == "__main__":
    main()
