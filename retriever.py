"""
Online retrieval pipeline: parse query → filter → semantic search → rerank.

Used by recommend.py (CLI) and api.py (API server).
"""

import json
from dataclasses import dataclass, field

import numpy as np
from openai import OpenAI

from indexer import EMBEDDING_MODEL


# ---------------------------------------------------------------------------
# Query parsing
# ---------------------------------------------------------------------------

@dataclass
class HardFilters:
    cast_includes: list[str] = field(default_factory=list)
    director: str | None = None
    year_min: int | None = None
    year_max: int | None = None
    genres_include: list[str] = field(default_factory=list)
    genres_exclude: list[str] = field(default_factory=list)
    original_language: str | None = None
    runtime_min: float | None = None
    runtime_max: float | None = None


@dataclass
class ParsedQuery:
    semantic_query: str = ""
    positive_title_anchors: list[str] = field(default_factory=list)
    negative_title_anchors: list[str] = field(default_factory=list)
    hard_filters: HardFilters = field(default_factory=HardFilters)


PARSER_SYSTEM_PROMPT = """\
You are a movie query parser. Given a natural language query about movies, extract structured information.

Return a JSON object with these fields:
- "semantic_query": A rich prose rewrite of the user's intent focused on themes, mood, tone, \
and plot elements. Expand with related terms to improve semantic search. ONLY leave this as an \
empty string if the user's query is purely a filter with no thematic or descriptive content \
(e.g. "all Tom Hanks movies" or "movies directed by Spielberg"). If the query contains ANY \
descriptive language, always generate a semantic query.
- "positive_title_anchors": List of movie titles the user wants something SIMILAR to. Only \
include titles explicitly mentioned.
- "negative_title_anchors": List of movie titles the user wants something DIFFERENT from.
- "hard_filters": An object with these fields (use null for unspecified):
  - "cast_includes": list of actor/actress names mentioned
  - "director": director name if mentioned, else null
  - "year_min": earliest year if specified, else null
  - "year_max": latest year if specified, else null
  - "genres_include": list of genres to include (use TMDB names: Action, Adventure, Animation, \
Comedy, Crime, Documentary, Drama, Family, Fantasy, History, Horror, Music, Mystery, Romance, \
Science Fiction, TV Movie, Thriller, War, Western)
  - "genres_exclude": list of genres to exclude
  - "original_language": ISO 639-1 code if specified (e.g. "fr", "ko"), else null
  - "runtime_min": minimum runtime in minutes if specified, else null
  - "runtime_max": maximum runtime in minutes if specified, else null

IMPORTANT: Extract what the user states or clearly implies. Make reasonable inferences a human \
would make — e.g. "live action" implies excluding Animation, "recent" implies the last 5 years, \
"classic" implies older films. But do NOT hallucinate constraints from vague descriptions — \
"a cozy movie" should NOT produce runtime_max or year constraints.
"""


def parse_query(raw_query: str, client: OpenAI) -> ParsedQuery:
    """Use GPT to parse natural language query into structured form."""
    response = client.chat.completions.create(
        model="gpt-5.5",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": PARSER_SYSTEM_PROMPT},
            {"role": "user", "content": raw_query},
        ],
        temperature=1,
    )

    data = json.loads(response.choices[0].message.content)
    filters = data.get("hard_filters", {})

    return ParsedQuery(
        semantic_query=data.get("semantic_query", ""),
        positive_title_anchors=data.get("positive_title_anchors", []),
        negative_title_anchors=data.get("negative_title_anchors", []),
        hard_filters=HardFilters(
            cast_includes=filters.get("cast_includes") or [],
            director=filters.get("director"),
            year_min=filters.get("year_min"),
            year_max=filters.get("year_max"),
            genres_include=filters.get("genres_include") or [],
            genres_exclude=filters.get("genres_exclude") or [],
            original_language=filters.get("original_language"),
            runtime_min=filters.get("runtime_min"),
            runtime_max=filters.get("runtime_max"),
        ),
    )


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def apply_filters(metadata: list[dict], parsed: ParsedQuery) -> list[int]:
    """Apply hard filters to metadata, return indices of matching movies."""
    f = parsed.hard_filters
    indices = []

    for i, m in enumerate(metadata):
        if f.year_min and m.get("release_year") and m["release_year"] < f.year_min:
            continue
        if f.year_max and m.get("release_year") and m["release_year"] > f.year_max:
            continue
        if f.runtime_min and m.get("runtime") and m["runtime"] < f.runtime_min:
            continue
        if f.runtime_max and m.get("runtime") and m["runtime"] > f.runtime_max:
            continue
        if f.original_language and m.get("original_language", "").lower() != f.original_language.lower():
            continue

        if f.genres_include:
            movie_genres = [g.lower() for g in m.get("genres", [])]
            if not all(g.lower() in movie_genres for g in f.genres_include):
                continue
        if f.genres_exclude:
            movie_genres = [g.lower() for g in m.get("genres", [])]
            if any(g.lower() in movie_genres for g in f.genres_exclude):
                continue

        if f.cast_includes:
            movie_cast = " ".join(m.get("top_cast", [])).lower()
            if not all(name.lower() in movie_cast for name in f.cast_includes):
                continue
        if f.director:
            if f.director.lower() not in m.get("director", "").lower():
                continue

        indices.append(i)

    return indices


# ---------------------------------------------------------------------------
# Anchor resolution
# ---------------------------------------------------------------------------

def resolve_anchors(titles: list[str], metadata: list[dict]) -> list[int]:
    """Resolve title strings to metadata indices. Exact match first, then substring."""
    resolved = []
    title_lower_map = {m["title"].lower(): i for i, m in enumerate(metadata)}

    for title in titles:
        t = title.lower().strip()
        if t in title_lower_map:
            resolved.append(title_lower_map[t])
            continue
        for i, m in enumerate(metadata):
            if t in m["title"].lower():
                resolved.append(i)
                break

    return resolved


# ---------------------------------------------------------------------------
# Filter labels (for transparency)
# ---------------------------------------------------------------------------

def _filter_labels(parsed: ParsedQuery) -> list[str]:
    """Human-readable labels for active hard filters. Used to tell the user
    which constraints a returned movie satisfied."""
    f = parsed.hard_filters
    labels = []
    if f.director:
        labels.append(f"Director: {f.director}")
    if f.cast_includes:
        labels.extend(f"Cast: {c}" for c in f.cast_includes)
    if f.year_min and f.year_max:
        labels.append(f"{f.year_min}–{f.year_max}")
    elif f.year_min:
        labels.append(f"From {f.year_min}")
    elif f.year_max:
        labels.append(f"Until {f.year_max}")
    if f.runtime_min:
        labels.append(f"≥ {int(f.runtime_min)} min")
    if f.runtime_max:
        labels.append(f"≤ {int(f.runtime_max)} min")
    if f.original_language:
        labels.append(f"Lang: {f.original_language}")
    labels.extend(f.genres_include)
    labels.extend(f"Not {g}" for g in f.genres_exclude)
    return labels


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def embed_query(text: str, client: OpenAI) -> np.ndarray:
    """Embed a single query string. Returns L2-normalized vector."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
    vec = np.array(response.data[0].embedding, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    return vec


def search(
    raw_query: str,
    metadata: list[dict],
    embeddings: np.ndarray,
    client: OpenAI,
    k: int = 10,
) -> tuple[ParsedQuery, list[dict]]:
    """
    Full retrieval pipeline:
    1. Parse query into structured form (LLM)
    2. Apply hard filters to narrow candidates
    3. Build query vector with optional anchor blending
    4. Cosine similarity search over candidates
    5. Rerank with light rating boost, rescale scores
    """
    parsed = parse_query(raw_query, client)

    pre_fallback_candidates = apply_filters(metadata, parsed)
    candidate_indices = pre_fallback_candidates
    filters_were_applied = bool(pre_fallback_candidates)
    if not candidate_indices:
        candidate_indices = list(range(len(metadata)))

    # If filters narrowed the set, every returned movie satisfied all of them.
    # If the filter was empty (or fell back to all), no per-movie filter match.
    matched_filter_labels = _filter_labels(parsed) if filters_were_applied else []

    # Pure-filter queries (no semantic content) — sort by rating
    if not parsed.semantic_query.strip():
        rated = [(i, metadata[i].get("weighted_rating", 0)) for i in candidate_indices]
        rated.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, _ in rated[:k]:
            result = dict(metadata[idx])
            result["score"] = 1.0
            result["match_signals"] = {
                "ranking_mode": "pure_filter",
                "filters_matched": matched_filter_labels,
                "cosine_similarity": None,
                "anchors_blended": [],
                "rating_boost": None,
                "tie_broken_by_rating": False,
                "weighted_rating": float(metadata[idx].get("weighted_rating", 0.0)),
            }
            results.append(result)
        return parsed, results

    query_vec = embed_query(parsed.semantic_query, client)

    # Anchor blending: q + mean(positives) - 0.5 * mean(negatives)
    pos_indices = resolve_anchors(parsed.positive_title_anchors, metadata)
    neg_indices = resolve_anchors(parsed.negative_title_anchors, metadata)

    if pos_indices:
        query_vec = query_vec + embeddings[pos_indices].mean(axis=0)
    if neg_indices:
        query_vec = query_vec - 0.5 * embeddings[neg_indices].mean(axis=0)

    # Exclude anchor movies from candidates
    anchor_set = set(pos_indices) | set(neg_indices)
    if anchor_set:
        candidate_indices = [i for i in candidate_indices if i not in anchor_set]

    query_vec /= np.linalg.norm(query_vec)

    # Cosine similarity (dot product — all vectors are L2-normalized)
    similarities = embeddings[candidate_indices] @ query_vec

    # Light rating boost to break ties
    max_rating = max(metadata[i].get("weighted_rating", 0) for i in candidate_indices) or 1
    rating_boosts = np.array([
        metadata[i].get("weighted_rating", 0) / max_rating
        for i in candidate_indices
    ])
    scores = similarities + 0.05 * rating_boosts

    # Top-k under each ranking — we compare to detect rating-boost tie-breaks.
    top_k_with_boost = np.argsort(scores)[::-1][:k]
    top_k_no_boost = np.argsort(similarities)[::-1][:k]
    rank_with_boost = {int(li): r for r, li in enumerate(top_k_with_boost)}
    rank_no_boost = {int(li): r for r, li in enumerate(top_k_no_boost)}

    # Raw cosine clusters in 0.2–0.55. Map to user-friendly 0–1 range.
    # Filter-passing movies get a floor boost since the filter is itself a relevance signal.
    FLOOR, CEIL = 0.20, 0.65
    f = parsed.hard_filters
    has_filters = any([
        f.cast_includes, f.director, f.year_min, f.year_max,
        f.genres_include, f.genres_exclude, f.original_language,
        f.runtime_min, f.runtime_max,
    ])

    anchors_blended = list(parsed.positive_title_anchors) if pos_indices else []

    results = []
    for local_idx in top_k_with_boost:
        local_idx = int(local_idx)
        global_idx = candidate_indices[local_idx]
        result = dict(metadata[global_idx])
        raw = float(scores[local_idx])
        base = max(0.0, min(1.0, (raw - FLOOR) / (CEIL - FLOOR)))
        result["score"] = round(0.50 + 0.50 * base, 3) if has_filters else round(base, 3)

        # Tie-break detection: did the rating boost change this movie's
        # position in the top-k vs. ranking by raw cosine alone?
        rank_now = rank_with_boost[local_idx]
        rank_alt = rank_no_boost.get(local_idx)
        tie_broken = rank_alt is None or rank_alt != rank_now

        result["match_signals"] = {
            "ranking_mode": "semantic",
            "filters_matched": matched_filter_labels,
            "cosine_similarity": round(float(similarities[local_idx]), 4),
            "anchors_blended": anchors_blended,
            "rating_boost": round(float(0.05 * rating_boosts[local_idx]), 4),
            "tie_broken_by_rating": bool(tie_broken),
            "weighted_rating": float(metadata[global_idx].get("weighted_rating", 0.0)),
        }
        results.append(result)

    return parsed, results
