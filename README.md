# Movie Recommendation System

Describe what you want: a mood, a genre, an actor, a movie you liked and get the results.

## Start Guide

Add movie data to the relevant folder
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY
python api.py                 # http://localhost:8000
```

The embedding index builds automatically on first run (~2 min). For CLI usage:

```bash
python recommend.py                                   # interactive REPL
python recommend.py --query "movies like Inception"    # single query
```

## Architecture

```
Query → LLM Parser → Hard Filters → Semantic Search → Rerank → Top-k results
```

1. **LLM Parser** (`gpt-4o-mini`) — rewrites the query for embedding, extracts title anchors and structured filters (genre, year, cast, director, language, runtime)
2. **Hard Filters** — narrows candidates by structured fields; falls back to unfiltered if empty
3. **Semantic Search** — embeds rewritten query (`text-embedding-3-small`), blends anchor vectors, cosine similarity
4. **Rerank** — light weighted-rating boost, rescale to 0-100%

## Project Structure

```
recommend.py       CLI (REPL + single query)
api.py             HTTP API + frontend serving
indexer.py         Data loading, embedding, caching
retriever.py       Query parsing, filtering, search, reranking
index.html         Web frontend
```

## Trade-offs

**Why hybrid search?** Embeddings can't handle "under 2 hours"; filters can't capture "cozy rainy-day vibe". Combining them gets both.

**Why no vector DB?** Cosine similarity over 9k vectors in numpy runs very fast.

**Biggest improvement I'd make with more time:** Generate per-movie "essence" descriptions via LLM.  This follows from Rok Novosel's [Building a Movie Recommendation Agent](https://rokn.io/posts/building-movie-recommendation-agent), where LLM-generated descriptions capturing tone and atmosphere (rather than plot) produced richer embeddings for semantic search.

## Example Queries

| Query | Filters applied | Top results |
|---|---|---|
| `a mind-bending sci-fi like Primer or Memento` | genre: Sci-Fi, anchors: Primer, Memento | Timecrimes, Synchronicity, Predestination |
| `Tom Hanks live action` | cast: Tom Hanks, exclude: Animation | Captain Phillips, Forrest Gump, Sully |
| `a feel-good 90s romcom under 2 hours` | year: 1990–99, genre: Comedy+Romance, runtime ≤ 120min | You've Got Mail, Pretty Woman, Four Weddings |
| `a French thriller from the 2000s` | year: 2000–09, genre: Thriller, lang: fr | Tell No One, The Beat That My Heart Skipped |
