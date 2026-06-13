"""
End-to-end pipeline: PDF → Markdown → Chapter Split → Section Chunk → Embed → ChromaDB.

Usage:
    python pipeline.py path/to/document.pdf
    python pipeline.py path/to/pdf_dir/    (process all PDFs in directory)
"""

import re
import sys
import shutil
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from liteparse import LiteParse

CHROMA_DIR = Path("chroma_db")
TEMP_DIR = Path(".pipeline_temp")

CHAPTER_RE = re.compile(r'^\s*CHAPTER\s+((?:[IVXLCDM]+[A-Z]?|\d+))\s*$')
SECTION_RE = re.compile(r'^\s*(\d+[A-Z]*)\.\s+')

ROMAN_MAP = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}


def roman_to_int(s):
    base = re.match(r'([IVXLCDM]+)', s)
    if not base:
        return 0
    s = base.group(1)
    result, prev = 0, 0
    for c in reversed(s):
        curr = ROMAN_MAP.get(c, 0)
        result += curr if curr >= prev else -curr
        prev = curr
    return result


def is_junk_line(line):
    stripped = line.strip()
    if not stripped:
        return True
    if re.match(r'^\d+$', stripped) and len(stripped) <= 4:
        return True
    if re.match(r'^[\s_\-—=]+$', stripped):
        return True
    return False


def pdf_to_markdown(pdf_path):
    """Convert PDF to markdown using liteparse."""
    parser = LiteParse()
    result = parser.parse(str(pdf_path))
    md_path = TEMP_DIR / f"{pdf_path.stem}.md"
    md_path.write_text(result.text, encoding='utf-8')
    return md_path


def find_content_boundary(lines):
    """Detect where actual content begins (after TOC)."""
    for i, line in enumerate(lines):
        s = line.strip()
        if 'BE it enacted' in s and 'Parliament' in s:
            return i
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith('An Act to') or s.startswith('An Act for'):
            return i
    chapter_i_indices = []
    for i, line in enumerate(lines):
        m = CHAPTER_RE.match(line)
        if m and roman_to_int(m.group(1)) == 1:
            chapter_i_indices.append(i)
    if len(chapter_i_indices) >= 2:
        return chapter_i_indices[1]
    return 0


def extract_chapter_title(lines, start_idx):
    title_parts = []
    for i in range(start_idx + 1, min(start_idx + 15, len(lines))):
        line = lines[i]
        if is_junk_line(line):
            continue
        stripped = line.strip()
        if CHAPTER_RE.match(line):
            break
        if stripped in ('SECTIONS',):
            break
        if SECTION_RE.match(line):
            break
        title_parts.append(stripped)
    title = ' '.join(title_parts)
    title = re.sub(r'\s*[—–\-]\s*', ' ', title)
    title = re.sub(r'\d+\[', '', title)
    title = re.sub(r'\]', '', title)
    title = re.sub(r'\s+', ' ', title).strip(' .,;:')
    return title or 'Untitled'


def split_into_chapters(content_lines):
    chapters = []
    start = None
    current_num = None
    current_lines = []

    for i, line in enumerate(content_lines):
        m = CHAPTER_RE.match(line)
        if m:
            if current_num is not None:
                chapters.append({
                    'number': current_num,
                    'title': extract_chapter_title(content_lines, start),
                    'lines': current_lines
                })
            current_num = m.group(1)
            start = i
            current_lines = [line]
        elif current_num is not None:
            current_lines.append(line)

    if current_num is not None:
        chapters.append({
            'number': current_num,
            'title': extract_chapter_title(content_lines, start),
            'lines': current_lines
        })

    return chapters


def extract_sections(text):
    lines = text.split('\n')
    sections = []
    current_num = None
    current_lines = []

    for line in lines:
        m = SECTION_RE.match(line)
        if m:
            if current_num is not None:
                sections.append({
                    'number': current_num,
                    'text': '\n'.join(current_lines)
                })
            current_num = m.group(1)
            current_lines = [line]
        elif current_num is not None:
            current_lines.append(line)

    if current_num is not None:
        sections.append({
            'number': current_num,
            'text': '\n'.join(current_lines)
        })

    return sections


def process_pdf(pdf_path, model, collection, force=False):
    """Process a single PDF through the full pipeline."""
    print(f"\n{'='*60}")
    print(f"Processing: {pdf_path.name}")

    act_name = pdf_path.stem

    existing_md = pdf_path.with_suffix('.md')
    if existing_md.exists() and not force:
        md_path = existing_md
        print(f"  Markdown already exists, using {md_path.name}")
    else:
        md_path = pdf_to_markdown(pdf_path)
        print(f"  Parsed PDF -> {md_path.name}")

    text = md_path.read_text(encoding='utf-8')
    lines = text.split('\n')

    boundary = find_content_boundary(lines)
    if boundary > 0:
        print(f"  TOC skipped, content starts at line {boundary + 1}")
    content = lines[boundary:]

    chapters = split_into_chapters(content)
    print(f"  Found {len(chapters)} chapter(s)")

    if not chapters:
        print(f"  [!] No chapters found. Skipping.")
        return 0

    section_chunks = []
    for ch in chapters:
        raw = '\n'.join(ch['lines'])
        sections = extract_sections(raw)
        for sec in sections:
            section_chunks.append({
                'text': sec['text'],
                'metadata': {
                    'act': act_name,
                    'chapter': ch['number'],
                    'chapter_title': ch['title'],
                    'section': sec['number'],
                }
            })

    print(f"  Extracted {len(section_chunks)} section chunk(s)")

    if not section_chunks:
        return 0

    texts = []
    metadatas = []
    ids = []

    for idx, chunk in enumerate(section_chunks):
        meta = chunk['metadata']
        text = chunk['text']
        prepend = f"[Act: {meta['act']} | Chapter {meta['chapter']}: {meta['chapter_title']} | Section {meta['section']}]"
        texts.append(f"{prepend}\n{text}")
        metadatas.append(meta)
        ids.append(f"{meta['act']}_{meta['chapter']}_sec{meta['section']}_{idx}")

    print(f"  Embedding {len(texts)} chunk(s)...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    batch_size = 100
    for i in range(0, len(texts), batch_size):
        end = min(i + batch_size, len(texts))
        collection.add(
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
        )

    print(f"  [OK] Indexed {len(texts)} chunk(s) into ChromaDB")
    return len(section_chunks)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="PDF ingestion pipeline for Legal Knowledge Centre")
    parser.add_argument("input", help="PDF file or directory of PDFs")
    parser.add_argument("--force", "-f", action="store_true", help="Re-parse PDF even if markdown already exists")
    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_dir():
        pdf_files = sorted(input_path.glob("*.pdf"))
        if not pdf_files:
            print(f"No PDF files found in {input_path}")
            sys.exit(1)
        print(f"Found {len(pdf_files)} PDF(s) in directory")
    elif input_path.is_file() and input_path.suffix.lower() == '.pdf':
        pdf_files = [input_path]
    else:
        print(f"Invalid input: {input_path}. Provide a PDF file or directory.")
        sys.exit(1)

    TEMP_DIR.mkdir(exist_ok=True)

    print(f"Loading embedding model: BAAI/bge-base-en-v1.5")
    model = SentenceTransformer('BAAI/bge-base-en-v1.5')
    print(f"  Dimension: {model.get_sentence_embedding_dimension()}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="legal_acts",
        metadata={"hnsw:space": "cosine"}
    )

    total = 0
    for pdf_path in pdf_files:
        try:
            total += process_pdf(pdf_path, model, collection, force=args.force)
        except Exception as e:
            print(f"  [ERROR] Failed: {e}")

    shutil.rmtree(TEMP_DIR, ignore_errors=True)

    print(f"\n{'='*60}")
    print(f"Pipeline complete. {total} total chunk(s) indexed.")
    print(f"Run 'python search.py' to query the updated index.")


if __name__ == '__main__':
    main()
