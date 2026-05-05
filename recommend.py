"""
CLI entry point for the movie recommendation system.

Usage:
    python recommend.py              # interactive REPL
    python recommend.py --build      # (re)build the embedding index
    python recommend.py --query "…"  # single query, then exit
"""

import argparse

from dotenv import load_dotenv
from openai import OpenAI

from indexer import build_index, load_index, CACHE_DIR
from retriever import search


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Movie Recommendation System")
    parser.add_argument("--build", action="store_true", help="(Re)build the embedding index")
    parser.add_argument("--query", type=str, help="Single query (non-interactive)")
    args = parser.parse_args()

    client = OpenAI()

    if args.build:
        print("Building index...")
        build_index()
        print("Index built successfully.")
        if not args.query:
            return

    print("Loading index...")
    cached = load_index(CACHE_DIR)
    if cached is None:
        print("No index found. Building index first (this takes ~2 minutes)...")
        metadata, embeddings = build_index()
    else:
        metadata, embeddings = cached

    print(f"Ready — {len(metadata)} movies indexed.\n")

    if args.query:
        _handle_query(args.query, metadata, embeddings, client)
        return

    print("What kind of movie are you looking for?")
    print("(Type 'quit' or Ctrl+C to exit)\n")

    while True:
        try:
            query = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        _handle_query(query, metadata, embeddings, client)
        print()


def _handle_query(query: str, metadata: list[dict], embeddings, client: OpenAI):
    """Process a single query and print results."""
    print("Parsing your query...")
    parsed, results = search(query, metadata, embeddings, client)

    # Show applied filters
    f = parsed.hard_filters
    filter_parts = []
    if f.year_min or f.year_max:
        filter_parts.append(f"year {f.year_min or '?'}–{f.year_max or '?'}")
    if f.genres_include:
        filter_parts.append(f"genre: {', '.join(f.genres_include)}")
    if f.genres_exclude:
        filter_parts.append(f"excluding: {', '.join(f.genres_exclude)}")
    if f.director:
        filter_parts.append(f"director: {f.director}")
    if f.cast_includes:
        filter_parts.append(f"cast: {', '.join(f.cast_includes)}")
    if f.runtime_max:
        filter_parts.append(f"runtime ≤ {f.runtime_max}min")
    if f.original_language:
        filter_parts.append(f"language: {f.original_language}")
    if filter_parts:
        print(f"Applied filters: {', '.join(filter_parts)}")

    if parsed.positive_title_anchors:
        print(f"Similar to: {', '.join(parsed.positive_title_anchors)}")

    if not results:
        print("No movies found matching your criteria.")
        return

    print(f"\n{len(results)} recommendations:\n")
    for i, r in enumerate(results, 1):
        genres = ", ".join(r.get("genres", []))
        year = r.get("release_year", "?")
        score = r.get("score", 0)
        rating = r.get("vote_average", 0)
        print(f"{i}. {r['title']} ({year}) — ★{rating:.1f} — {score:.0%} match")
        print(f"   Genres: {genres}")
        if r.get("overview"):
            print(f"   {r['overview'][:150]}")
        print()


if __name__ == "__main__":
    main()
