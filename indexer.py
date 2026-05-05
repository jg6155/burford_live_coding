"""
Offline indexing pipeline: load CSVs, merge, build composite documents,
embed with OpenAI, and cache to disk.

Run directly to (re)build the index:
    python indexer.py
"""

import ast
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

DATA_DIR = Path("movie_data")
CACHE_DIR = Path("cache")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS = 1536
BATCH_SIZE = 100  # docs per embedding API call
MIN_VOTE_COUNT = 50


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_movies(data_dir: Path) -> pd.DataFrame:
    """Load movies_metadata.csv, handling the split header quirk."""
    path = data_dir / "movies_metadata.csv"

    # Read raw lines to detect the split-header issue:
    # the CSV sometimes has the header spanning two lines.
    with open(path, "r") as f:
        first_line = f.readline().strip()

    # Expected full header columns
    expected_cols = [
        "adult", "belongs_to_collection", "budget", "genres", "homepage",
        "id", "imdb_id", "original_language", "original_title", "overview",
        "popularity", "poster_path", "production_companies",
        "production_countries", "release_date", "revenue", "runtime",
        "spoken_languages", "status", "tagline", "title", "video",
        "vote_average", "vote_count",
    ]

    if first_line.count(",") < 20:
        # Header is split — skip the first two lines and assign columns manually
        df = pd.read_csv(
            path, header=None, skiprows=2, names=expected_cols,
            low_memory=False, on_bad_lines="skip",
        )
    else:
        df = pd.read_csv(path, low_memory=False, on_bad_lines="skip")

    # Clean up id column — some rows have non-numeric ids
    df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
    df["id"] = df["id"].astype(int)

    # Filter
    df = df[df["adult"].astype(str).str.lower() != "true"]
    df = df[df["overview"].notna() & (df["overview"].str.len() > 20)]
    df = df[pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(float) >= MIN_VOTE_COUNT]
    df = df[df["status"].fillna("").str.lower() == "released"]

    # Parse fields
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce")
    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year

    # Parse genres JSON
    df["genres"] = df["genres"].apply(_parse_json_list)
    df["genre_names"] = df["genres"].apply(lambda gs: [g["name"] for g in gs if "name" in g])

    print(f"  Loaded {len(df)} movies after filtering")
    return df


def load_keywords(data_dir: Path) -> pd.DataFrame:
    """Load keywords.csv → DataFrame with id and keyword_names columns."""
    path = data_dir / "keywords.csv"
    df = pd.read_csv(path)
    df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
    df["id"] = df["id"].astype(int)
    df["keyword_list"] = df["keywords"].apply(_parse_json_list)
    df["keyword_names"] = df["keyword_list"].apply(
        lambda ks: [k["name"] for k in ks if "name" in k][:10]
    )
    return df[["id", "keyword_names"]]


def load_credits(data_dir: Path) -> pd.DataFrame:
    """Load credits.csv → DataFrame with id, director, top_cast columns."""
    path = data_dir / "credits.csv"
    df = pd.read_csv(path)
    df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
    df["id"] = df["id"].astype(int)

    df["cast_parsed"] = df["cast"].apply(_parse_json_list)
    df["crew_parsed"] = df["crew"].apply(_parse_json_list)

    df["top_cast"] = df["cast_parsed"].apply(
        lambda cs: [c["name"] for c in cs[:5] if "name" in c]
    )
    df["director"] = df["crew_parsed"].apply(
        lambda cs: next((c["name"] for c in cs if c.get("job") == "Director"), "")
    )
    return df[["id", "director", "top_cast"]]


def _parse_json_list(raw):
    """Safely parse a stringified list of dicts (e.g. genres, keywords)."""
    if not isinstance(raw, str):
        return []
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []


# ---------------------------------------------------------------------------
# Document construction
# ---------------------------------------------------------------------------

def build_documents(movies: pd.DataFrame) -> list[dict]:
    """Build a list of {metadata, doc_text} dicts for embedding."""
    docs = []
    for _, row in movies.iterrows():
        # Composite embedding doc: title + keywords + overview
        parts = []
        title_year = f"{row['title']} ({int(row['release_year'])})" if pd.notna(row["release_year"]) else row["title"]
        parts.append(f"Title: {title_year}")

        kws = row.get("keyword_names", [])
        if kws:
            parts.append(f"Keywords: {', '.join(kws)}")

        overview = str(row["overview"])[:500]
        parts.append(f"Overview: {overview}")

        doc_text = "\n".join(parts)

        # Metadata for filtering and display (not embedded)
        meta = {
            "id": int(row["id"]),
            "title": str(row["title"]),
            "release_year": int(row["release_year"]) if pd.notna(row["release_year"]) else None,
            "runtime": float(row["runtime"]) if pd.notna(row["runtime"]) else None,
            "original_language": str(row.get("original_language", "")),
            "genres": row.get("genre_names", []),
            "director": str(row.get("director", "")),
            "top_cast": row.get("top_cast", []),
            "overview": str(row["overview"]),
            "tagline": str(row.get("tagline", "")) if pd.notna(row.get("tagline")) else "",
            "vote_average": float(row["vote_average"]),
            "vote_count": int(row["vote_count"]),
            "weighted_rating": float(row.get("weighted_rating", row["vote_average"])),
        }
        docs.append({"meta": meta, "doc_text": doc_text})
    return docs


def compute_weighted_ratings(df: pd.DataFrame) -> pd.Series:
    """IMDB weighted rating formula."""
    m = 100  # minimum votes threshold
    C = df["vote_average"].mean()
    v = df["vote_count"]
    R = df["vote_average"]
    return (v / (v + m)) * R + (m / (v + m)) * C


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_documents(docs: list[dict], client: OpenAI) -> np.ndarray:
    """Embed all documents using OpenAI API. Returns (N, 1536) float32 array."""
    texts = [d["doc_text"] for d in docs]
    all_embeddings = np.zeros((len(texts), EMBEDDING_DIMS), dtype=np.float32)

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
        print(f"  Embedding batch {batch_num}/{total_batches} ({len(batch)} docs)...")

        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        for j, item in enumerate(response.data):
            all_embeddings[i + j] = item.embedding

        # Respect rate limits
        if i + BATCH_SIZE < len(texts):
            time.sleep(0.2)

    # L2-normalize so dot product = cosine similarity
    norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    all_embeddings /= norms

    return all_embeddings


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def save_index(docs: list[dict], embeddings: np.ndarray, cache_dir: Path):
    """Persist embeddings and metadata to disk."""
    cache_dir.mkdir(exist_ok=True)

    np.save(cache_dir / "embeddings.npy", embeddings)

    metadata = [d["meta"] for d in docs]
    with open(cache_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    # Save a content hash so we can detect stale caches
    content_hash = _hash_docs(docs)
    with open(cache_dir / "content_hash.txt", "w") as f:
        f.write(content_hash)

    print(f"  Saved index: {len(docs)} movies, {embeddings.shape} embeddings")


def load_index(cache_dir: Path) -> tuple[list[dict], np.ndarray] | None:
    """Load cached index from disk. Returns None if not found."""
    emb_path = cache_dir / "embeddings.npy"
    meta_path = cache_dir / "metadata.json"
    if not emb_path.exists() or not meta_path.exists():
        return None

    embeddings = np.load(emb_path)
    with open(meta_path) as f:
        metadata = json.load(f)

    print(f"  Loaded cached index: {len(metadata)} movies")
    return metadata, embeddings


def _hash_docs(docs: list[dict]) -> str:
    """Hash all doc texts to detect content changes."""
    h = hashlib.sha256()
    for d in docs:
        h.update(d["doc_text"].encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_index(data_dir: Path = DATA_DIR, cache_dir: Path = CACHE_DIR) -> tuple[list[dict], np.ndarray]:
    """Full pipeline: load data → build docs → embed → cache."""
    client = OpenAI()

    print("Loading data...")
    movies = load_movies(data_dir)
    keywords = load_keywords(data_dir)
    credits = load_credits(data_dir)

    # Merge — drop duplicate ids from keywords/credits to avoid row multiplication
    keywords = keywords.drop_duplicates(subset="id")
    credits = credits.drop_duplicates(subset="id")
    movies = movies.drop_duplicates(subset="id")
    movies = movies.merge(keywords, on="id", how="left")
    movies = movies.merge(credits, on="id", how="left")

    # Fill missing after merge
    movies["keyword_names"] = movies["keyword_names"].apply(lambda x: x if isinstance(x, list) else [])
    movies["top_cast"] = movies["top_cast"].apply(lambda x: x if isinstance(x, list) else [])
    movies["director"] = movies["director"].fillna("")

    # Weighted ratings
    movies["weighted_rating"] = compute_weighted_ratings(movies)

    print("Building documents...")
    docs = build_documents(movies)
    print(f"  Built {len(docs)} documents")

    print("Embedding documents...")
    embeddings = embed_documents(docs, client)

    print("Saving index...")
    save_index(docs, embeddings, cache_dir)

    metadata = [d["meta"] for d in docs]
    return metadata, embeddings


if __name__ == "__main__":
    build_index()
    print("Done.")
