"""
Ingest chapter-wise markdown files into ChromaDB with embeddings.

Usage: python ingest.py
"""

import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

OUTPUT_DIR = Path("data/output")
CHROMA_DIR = Path("chroma_db")
CHUNK_PATTERN = re.compile(r'^## Section\s+(\d+[A-Z]*)\s*$')
CHAPTER_PATTERN = re.compile(r'^#\s+Chapter\s+(\S+):\s*(.+)$')


def extract_chunks_from_file(filepath):
    act_name = filepath.parent.name
    chapter_file = filepath.name

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()

    lines = text.split('\n')

    chapter_num = "?"
    chapter_title = "?"

    chunks = []
    current_sec = None
    current_lines = []

    for line in lines:
        m_ch = CHAPTER_PATTERN.match(line)
        if m_ch:
            chapter_num = m_ch.group(1)
            chapter_title = m_ch.group(2).strip()

        m_sec = CHUNK_PATTERN.match(line)
        if m_sec:
            if current_sec is not None and current_lines:
                chunk_text = '\n'.join(current_lines).strip()
                if chunk_text:
                    chunks.append({
                        'text': chunk_text,
                        'metadata': {
                            'act': act_name,
                            'chapter_file': chapter_file,
                            'chapter': chapter_num,
                            'chapter_title': chapter_title,
                            'section': current_sec,
                        }
                    })
            current_sec = m_sec.group(1)
            current_lines = [line]
        elif current_sec is not None:
            current_lines.append(line)

    if current_sec is not None and current_lines:
        chunk_text = '\n'.join(current_lines).strip()
        if chunk_text:
            chunks.append({
                'text': chunk_text,
                'metadata': {
                    'act': act_name,
                    'chapter_file': chapter_file,
                    'chapter': chapter_num,
                    'chapter_title': chapter_title,
                    'section': current_sec,
                }
            })

    return chunks


def main():
    md_files = sorted(OUTPUT_DIR.rglob("*.md"))
    if not md_files:
        print(f"No .md files found in {OUTPUT_DIR}/")
        return

    print(f"Loading embedding model: BAAI/bge-base-en-v1.5")
    model = SentenceTransformer('BAAI/bge-base-en-v1.5')
    print(f"  Model dimension: {model.get_sentence_embedding_dimension()}")

    all_chunks = []
    for fp in md_files:
        chunks = extract_chunks_from_file(fp)
        all_chunks.extend(chunks)

    print(f"\nExtracted {len(all_chunks)} section chunks from {len(md_files)} files")

    texts = []
    metadatas = []
    ids = []

    for idx, chunk in enumerate(all_chunks):
        meta = chunk['metadata']
        text = chunk['text']

        prepend = f"[Act: {meta['act']} | Chapter {meta['chapter']}: {meta['chapter_title']} | Section {meta['section']}]"
        augmented = f"{prepend}\n{text}"

        texts.append(augmented)
        metadatas.append(meta)
        ids.append(f"{meta['act']}_{meta['chapter']}_sec{meta['section']}_{idx}")

    print(f"Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    print(f"Storing in ChromaDB at {CHROMA_DIR}/")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="legal_acts",
        metadata={"hnsw:space": "cosine"}
    )

    batch_size = 100
    for i in tqdm(range(0, len(texts), batch_size), desc="Storing batches"):
        end = min(i + batch_size, len(texts))
        collection.add(
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
        )

    print(f"\nDone! Indexed {len(texts)} chunks")
    print(f"Acts indexed: {sorted(set(m['act'] for m in metadatas))}")
    print(f"\nRun 'python search.py' to query.")


if __name__ == '__main__':
    main()
