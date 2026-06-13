"""
Generate knowledge cards (JSON) for all legal acts via OpenRouter.
Covers Feature 1 (one-liner), Feature 2 (summary), Feature 3 (key info).

Usage: python generate_knowledge_cards.py
"""

import json
import os
import re
import time
from pathlib import Path

from openai import OpenAI

OUTPUT_DIR = Path("data/output")
KNOWLEDGE_DIR = Path("data/knowledge_cards")

CHAPTER1_PATTERN = re.compile(r'^#\s+Chapter\s+\S+:\s*(.+)$', re.MULTILINE)
SECTION_PATTERN = re.compile(r'^## Section\s+\d+[A-Z]*\s*$', re.MULTILINE)

SYSTEM_PROMPT = """You are a legal knowledge assistant. Given the first chapter of an Indian legal Act, extract key information in plain language for non-legal users.

Return ONLY valid JSON with this exact structure:
{
  "act": "short name",
  "title": "full official title of the Act",
  "one_liner": "one sentence (15-20 words) describing what this law does",
  "summary": "easy-to-understand summary in max 250 words",
  "key_rights": ["list of rights granted to people under this law"],
  "important_provisions": ["list of key sections and what they do"],
  "important_penalties": ["list of penalties/punishments mentioned"],
  "who_can_benefit": ["list of people or entities protected by this law"]
}"""


def load_env():
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def get_chapter1_text(act_dir):
    md_files = sorted(act_dir.glob("*.md"))
    for fp in md_files:
        if "index" in fp.name:
            continue
        text = fp.read_text(encoding="utf-8")
        if re.match(r'^#\s+Chapter\s+\S+:', text):
            sections = re.split(r'^## Section\s+\d+[A-Z]*\s*$', text, flags=re.MULTILINE)
            header = re.search(r'^#\s+Chapter\s+\S+:\s*(.+)$', text, re.MULTILINE)
            title = header.group(1).strip() if header else fp.stem
            body = sections[1].strip() if len(sections) > 1 else text
            return fp, title, body[:8000]
    return None, None, None


def extract_json(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rsplit("```", 1)[0].strip()
    return json.loads(raw)


def generate_card(act_name, chapter1_text, chapter1_title, client, model="openai/gpt-oss-20b:free"):
    user_prompt = f"""Here is the first chapter ({chapter1_title}) of the {act_name}:

--- CHAPTER CONTENT START ---
{chapter1_text}
--- CHAPTER CONTENT END ---

Generate the knowledge card JSON as instructed."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=1500,
    )

    raw = response.choices[0].message.content
    card = extract_json(raw)
    card["source_chapter"] = chapter1_title
    return card


def main():
    load_env()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in .env")
        return

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    KNOWLEDGE_DIR.mkdir(exist_ok=True)

    act_dirs = sorted(OUTPUT_DIR.iterdir())
    found = 0

    for act_dir in act_dirs:
        if not act_dir.is_dir():
            continue

        act_name = act_dir.name
        out_path = KNOWLEDGE_DIR / f"{act_name}.json"
        if out_path.exists():
            print(f"  Skipping {act_name} (already exists)")
            continue

        fp, title, text = get_chapter1_text(act_dir)
        if not fp:
            print(f"  [!] No chapter file found for {act_name}")
            continue

        print(f"  Generating card for {act_name}...")
        last_error = None
        for attempt in range(3):
            try:
                card = generate_card(act_name, text, title, client)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(card, f, indent=2, ensure_ascii=False)
                print(f"  -> Saved {out_path}")
                found += 1
                last_error = None
                break
            except Exception as e:
                last_error = e
                wait = (attempt + 1) * 30
                print(f"  [RETRY {attempt+1}/3] {act_name}: {e} (waiting {wait}s)")
                time.sleep(wait)
        if last_error:
            print(f"  [ERROR] {act_name} failed after 3 attempts: {last_error}")
        time.sleep(5)

    print(f"\nDone. {found} card(s) generated in {KNOWLEDGE_DIR}/")


if __name__ == "__main__":
    main()
