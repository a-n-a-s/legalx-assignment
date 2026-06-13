"""
Semantic search over the indexed legal acts.

Usage:
    python search.py "your query here"
    python search.py "your query" --act gst_registration --top-k 10
"""

import sys
import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path("chroma_db")


def search(query, act_filter=None, top_k=5):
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

    return results


def format_results(results):
    if not results or not results['ids'][0]:
        print("  No results found.")
        return

    for i in range(len(results['ids'][0])):
        meta = results['metadatas'][0][i]
        doc = results['documents'][0][i]
        score = results['distances'][0][i] if results.get('distances') else None

        print(f"\n{'='*70}")
        print(f"Result {i+1}" + (f"  (score: {1-score:.4f})" if score else ""))
        print(f"  Act:     {meta['act']}")
        print(f"  Chapter: {meta['chapter']} - {meta['chapter_title']}")
        print(f"  Section: {meta['section']}")
        print(f"  File:    {meta.get('chapter_file', '(via pipeline)')}")
        print(f"{'-'*70}")

        text = doc.split('\n', 1)[1] if '\n' in doc else doc
        print(text[:600].strip())
        if len(text) > 600:
            print("  ...")


def main():
    parser = argparse.ArgumentParser(description="Search legal acts by semantic similarity")
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("--act", "-a", help="Filter by act name (e.g. gst_registration)")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results (default: 5)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")

    args = parser.parse_args()

    if not args.query and not args.interactive:
        parser.print_help()
        print("\nExample: python search.py \"what is the penalty for late filing\"")
        return

    if args.interactive:
        print("Legal Acts Semantic Search (type 'quit' to exit)")
        print("=" * 50)
        while True:
            try:
                q = input("\nQuery: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ('quit', 'exit', 'q'):
                break
            results = search(q, act_filter=args.act, top_k=args.top_k)
            format_results(results)
    elif args.query:
        results = search(args.query, act_filter=args.act, top_k=args.top_k)
        format_results(results)


if __name__ == '__main__':
    main()
