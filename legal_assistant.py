"""
AI Legal Assistant – RAG-powered Q&A over Indian legal acts.

Usage:
    python legal_assistant.py "What is the punishment for sexual assault under POCSO?"
    python legal_assistant.py "Who can file an RTI request?" --act right_to_information_act --interactive
"""

import json
import os
import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

CHROMA_DIR = Path("chroma_db")
KNOWLEDGE_DIR = Path("data/knowledge_cards")

SYSTEM_PROMPT = """You are a helpful legal assistant for Indian law. Answer the user's question based ONLY on the provided context from legal acts.

Guidelines:
- Answer in plain, simple language suitable for non-legal users.
- If the context does not contain enough information, say so clearly.
- Always cite the specific Act, Chapter, and Section numbers you are referencing.
- Keep answers concise and directly relevant to the question."""


def load_env():
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_knowledge_card(act_name):
    path = KNOWLEDGE_DIR / f"{act_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def retrieve_context(query, act_filter=None, top_k=5):
    model = SentenceTransformer('BAAI/bge-base-en-v1.5')
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection("legal_acts")

    query_embedding = model.encode(query, normalize_embeddings=True).tolist()
    where = {"act": act_filter} if act_filter else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
    )

    contexts = []
    for i in range(len(results['ids'][0])):
        meta = results['metadatas'][0][i]
        doc = results['documents'][0][i]
        text = doc.split('\n', 1)[1] if '\n' in doc else doc
        contexts.append({
            "act": meta['act'],
            "chapter": meta['chapter'],
            "chapter_title": meta['chapter_title'],
            "section": meta['section'],
            "text": text.strip(),
        })

    return contexts


def build_prompt(query, contexts, knowledge_card=None):
    parts = []

    if knowledge_card:
        parts.append("[REFERENCE SUMMARY]")
        parts.append(f"Act: {knowledge_card['title']}")
        parts.append(f"Summary: {knowledge_card['summary']}")
        parts.append("")

    parts.append("[RETRIEVED SECTIONS]")
    for i, ctx in enumerate(contexts, 1):
        parts.append(
            f"Context {i}: [Act: {ctx['act']} | "
            f"Chapter {ctx['chapter']}: {ctx['chapter_title']} | "
            f"Section {ctx['section']}]"
        )
        parts.append(ctx['text'][:1500])
        parts.append("")

    parts.append(f"[USER QUESTION]\n{query}")
    return "\n".join(parts)


def generate_answer(user_query, contexts, knowledge_card, client,
                    model="meta-llama/llama-3.3-70b-instruct:free"):
    context_text = build_prompt(user_query, contexts, knowledge_card)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context_text},
        ],
        temperature=0.3,
        max_tokens=1000,
    )

    return response.choices[0].message.content


def format_answer(answer, contexts):
    print(f"\n{answer}")
    print(f"\nSources:")
    seen = set()
    for ctx in contexts:
        key = f"{ctx['act']} → Chapter {ctx['chapter']}, Section {ctx['section']}"
        if key not in seen:
            seen.add(key)
            print(f"  • {key}")
    print()


def main():
    load_env()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in .env")
        return

    parser = argparse.ArgumentParser(description="AI Legal Assistant – RAG Q&A")
    parser.add_argument("query", nargs="?", help="Legal question")
    parser.add_argument("--act", "-a", help="Filter to a specific act")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of sections to retrieve (default: 5)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    args = parser.parse_args()

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    if args.interactive:
        print("Legal Assistant (type 'quit' to exit)")
        print("=" * 50)
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ('quit', 'exit', 'q'):
                break
            contexts = retrieve_context(q, act_filter=args.act, top_k=args.top_k)
            knowledge_card = load_knowledge_card(args.act) if args.act else None
            answer = generate_answer(q, contexts, knowledge_card, client)
            format_answer(answer, contexts)

    elif args.query:
        contexts = retrieve_context(args.query, act_filter=args.act, top_k=args.top_k)
        knowledge_card = load_knowledge_card(args.act) if args.act else None
        answer = generate_answer(args.query, contexts, knowledge_card, client)
        format_answer(answer, contexts)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
