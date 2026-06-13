"""
Split Indian Act markdown documents into chapter-wise files with section chunking.

Usage: python sources/splitter.py
"""

import re
from pathlib import Path

SOURCE_DIR = Path("data/sources")
OUTPUT_DIR = Path("data/output")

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


def find_content_boundary(lines):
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


def sanitize_filename(name):
    name = name.lower()
    name = re.sub(r'[^\w\s-]', '', name)
    name = re.sub(r'[-\s]+', '_', name)
    return name.strip('_')[:60]


def write_chapter_file(out_path, chapter_num, chapter_title, sections, raw_text):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"# Chapter {chapter_num}: {chapter_title}\n\n")
        if sections:
            for sec in sections:
                f.write(f"## Section {sec['number']}\n\n")
                f.write(sec['text'] + '\n\n')
        else:
            f.write(raw_text)


def process_file(filepath):
    name = filepath.stem
    print(f"\n{'=' * 60}")
    print(f"Processing: {name}")

    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')

    boundary = find_content_boundary(lines)
    content = lines[boundary:]
    print(f"  Content boundary at line {boundary + 1}")

    chapters = split_into_chapters(content)
    print(f"  Found {len(chapters)} chapter(s)")

    if not chapters:
        print(f"  [!] No chapters found in content!")
        return

    safe_name = sanitize_filename(name)
    out_dir = OUTPUT_DIR / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    padding = len(str(len(chapters)))

    for idx, ch in enumerate(chapters):
        raw = '\n'.join(ch['lines'])
        sections = extract_sections(raw)

        title_slug = sanitize_filename(ch['title'])[:40]
        fname = f"chapter_{idx + 1:0{padding}d}_{title_slug}.md"
        out_path = out_dir / fname

        write_chapter_file(out_path, ch['number'], ch['title'], sections, raw)

        sec_desc = f"{len(sections)} section(s)" if sections else "no sections"
        print(f"  -> {fname} ({sec_desc}, {len(raw)} chars)")

    with open(out_dir / 'index.txt', 'w', encoding='utf-8') as f:
        f.write(f"Index: {name}\n{'=' * 40}\n\n")
        for idx, ch in enumerate(chapters):
            raw = '\n'.join(ch['lines'])
            sections = extract_sections(raw)
            title_short = ch['title'][:80]
            f.write(f"  {idx + 1}. Chapter {ch['number']}: {title_short} ({len(sections)} sections)\n")
        f.write(f"\nTotal: {len(chapters)} chapters\n")

    print(f"  [OK] Wrote {len(chapters)} files to {out_dir}/")


def main():
    md_files = sorted(SOURCE_DIR.glob("*.md"))
    if not md_files:
        print(f"No .md files found in {SOURCE_DIR}")
        return
    print(f"Found {len(md_files)} markdown files to process")
    for f in md_files:
        process_file(f)
    print(f"\n{'=' * 60}")
    print("Done! All files split into chapter-wise outputs.")


if __name__ == '__main__':
    main()
