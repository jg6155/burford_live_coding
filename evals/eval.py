"""
Evaluation harness for the movie recommender.

Runs each query in the golden set through retriever.search() and computes
retrieval metrics so we can detect regressions and measure improvements
when iterating on architecture (parser prompt, filters, anchor blending,
rating boost, etc.).

Usage:
    python evals/eval.py                          # run, print summary
    python evals/eval.py --verbose                # per-query breakdown
    python evals/eval.py --output report.json     # save JSON report (diff across runs)
    python evals/eval.py --golden custom.json     # different golden set
    python evals/eval.py --k 5                    # top-k cutoff

Golden set format (evals/golden_set.json):
    [
      {
        "query": "a feel-good 90s romcom under 2 hours",
        "notes": "optional — what this query is testing",
        "relevant": [
          {"title": "You've Got Mail", "score": 1.0},
          {"title": "Notting Hill",    "score": 0.8}
        ]
      }
    ]

Graded relevance scores (0–1):
    1.0 = ideal match
    0.7–0.8 = strong match
    0.5 = acceptable / tangentially related
    omit titles that aren't relevant — don't list them with score 0

Titles are matched case-insensitively against the index. A title that doesn't
exist in the dataset will simply show up under "missing_expected" and lower
recall — informative, not an error.

Metrics:
    hit_rate  — at least one expected movie appeared in top-k
    precision — fraction of top-k that are in the golden set
    recall    — fraction of golden set found in top-k
    mrr       — reciprocal rank of first hit
    ndcg      — graded relevance, position-discounted (the headline metric)
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Allow running from any cwd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indexer import CACHE_DIR, build_index, load_index  # noqa: E402
from retriever import search  # noqa: E402


GOLDEN_PATH = Path(__file__).parent / "golden_set.json"


def _norm(title: str) -> str:
    return title.lower().strip()


def evaluate_query(query: str, expected: list[dict], retrieved: list[dict], k: int) -> dict:
    """Compute per-query metrics against a graded golden set."""
    expected_map = {_norm(e["title"]): float(e.get("score", 1.0)) for e in expected}
    retrieved_titles = [_norm(r["title"]) for r in retrieved[:k]]

    hits = [(i, t, expected_map[t]) for i, t in enumerate(retrieved_titles) if t in expected_map]
    n_hits = len(hits)

    precision = n_hits / k if k > 0 else 0.0
    recall = n_hits / len(expected_map) if expected_map else 0.0
    hit_rate = 1.0 if n_hits > 0 else 0.0
    mrr = 1.0 / (hits[0][0] + 1) if hits else 0.0

    dcg = sum(rel / math.log2(pos + 2) for pos, _, rel in hits)
    ideal = sorted(expected_map.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(pos + 2) for pos, rel in enumerate(ideal))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    missing = [t for t in expected_map if t not in retrieved_titles]

    return {
        "query": query,
        "k": k,
        "expected_count": len(expected_map),
        "hit_count": n_hits,
        "hit_rate": round(hit_rate, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "mrr": round(mrr, 3),
        "ndcg": round(ndcg, 3),
        "retrieved": [
            {
                "rank": i + 1,
                "title": r["title"],
                "score": r.get("score"),
                "matched": _norm(r["title"]) in expected_map,
                "expected_score": expected_map.get(_norm(r["title"])),
            }
            for i, r in enumerate(retrieved[:k])
        ],
        "missing_expected": missing,
    }


def aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    keys = ["hit_rate", "precision", "recall", "mrr", "ndcg"]
    return {key: round(sum(r[key] for r in results) / len(results), 3) for key in keys}


def print_summary(results: list[dict], agg: dict, verbose: bool):
    k = results[0]["k"] if results else 0
    print()
    print("=" * 72)
    print(f"Evaluation: {len(results)} queries, k={k}")
    print("=" * 72)

    if verbose:
        for r in results:
            print()
            print(f"Q: {r['query']}")
            print(
                f"   hits {r['hit_count']}/{r['expected_count']}  "
                f"prec={r['precision']:.2f}  rec={r['recall']:.2f}  "
                f"mrr={r['mrr']:.2f}  ndcg={r['ndcg']:.2f}"
            )
            for item in r["retrieved"]:
                marker = "✓" if item["matched"] else " "
                grade = f" [{item['expected_score']:.1f}]" if item["expected_score"] is not None else ""
                score = item.get("score")
                score_str = f"{score:.0%}" if isinstance(score, (int, float)) else "—"
                print(f"   {marker} [{item['rank']:2d}] {item['title']}{grade}  ({score_str})")
            if r["missing_expected"]:
                print(f"   ✗ missed: {', '.join(r['missing_expected'])}")
    else:
        print()
        for r in results:
            print(
                f"  ndcg={r['ndcg']:.2f}  prec={r['precision']:.2f}  "
                f"rec={r['recall']:.2f}  hits={r['hit_count']}/{r['expected_count']}  "
                f"| {r['query']}"
            )

    print()
    print("Aggregate:")
    print(f"  hit_rate   {agg['hit_rate']:.3f}")
    print(f"  precision  {agg['precision']:.3f}")
    print(f"  recall     {agg['recall']:.3f}")
    print(f"  mrr        {agg['mrr']:.3f}")
    print(f"  ndcg       {agg['ndcg']:.3f}")
    print()


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Movie recommender evaluation harness")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH, help="Path to golden set JSON")
    parser.add_argument("--k", type=int, default=10, help="Top-k cutoff for metrics")
    parser.add_argument("--output", type=Path, help="Write full JSON report to this path")
    parser.add_argument("--verbose", action="store_true", help="Print per-result detail")
    args = parser.parse_args()

    print(f"Loading index from {CACHE_DIR}...")
    cached = load_index(CACHE_DIR)
    if cached is None:
        print("No index found. Building (this takes ~2 min)...")
        metadata, embeddings = build_index()
    else:
        metadata, embeddings = cached
    print(f"  {len(metadata)} movies\n")

    with open(args.golden) as f:
        golden = json.load(f)
    print(f"Loaded {len(golden)} queries from {args.golden}\n")

    client = OpenAI()
    results = []
    for i, item in enumerate(golden, 1):
        query = item["query"]
        print(f"  [{i:2d}/{len(golden)}] {query}")
        _, retrieved = search(query, metadata, embeddings, client, k=args.k)
        results.append(evaluate_query(query, item.get("relevant", []), retrieved, args.k))

    agg = aggregate(results)
    print_summary(results, agg, args.verbose)

    if args.output:
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "golden_set": str(args.golden),
            "k": args.k,
            "results": results,
            "aggregate": agg,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report → {args.output}")


if __name__ == "__main__":
    main()
