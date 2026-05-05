"""
REST API server for the movie recommendation system.

Serves the frontend and provides a JSON API for recommendations.

Run:
    python api.py              # starts on http://localhost:8000
    python api.py --port 3001  # custom port

Endpoints:
    POST /api/recommend     — main recommendation endpoint
    GET  /api/health        — health check / index status
    GET  /                  — serves index.html frontend
"""

import argparse
import json
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import OpenAI

from indexer import load_index, build_index, CACHE_DIR
from retriever import search

load_dotenv()

# ---------------------------------------------------------------------------
# Global state (loaded once at startup)
# ---------------------------------------------------------------------------
_client: OpenAI = None
_metadata: list[dict] = None
_embeddings = None


def _init():
    """Load index and OpenAI client on first request."""
    global _client, _metadata, _embeddings
    if _client is not None:
        return

    _client = OpenAI()
    cached = load_index(CACHE_DIR)
    if cached is None:
        print("No index found. Building index (this takes ~2 minutes)...")
        _metadata, _embeddings = build_index()
    else:
        _metadata, _embeddings = cached
    print(f"API ready — {len(_metadata)} movies indexed.")


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class RecommendHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            _init()
            self._json_response(200, {
                "status": "ok",
                "movies_indexed": len(_metadata) if _metadata else 0,
            })
        elif path in ("", "/", "/index.html"):
            self._serve_frontend()
        else:
            self._json_response(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/recommend":
            self._handle_recommend()
        else:
            self._json_response(404, {"error": "not found"})

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _handle_recommend(self):
        _init()

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, ValueError):
            self._json_response(400, {"error": "invalid JSON body"})
            return

        query = body.get("query", "").strip()
        if not query:
            self._json_response(400, {"error": "query is required"})
            return

        k = body.get("k", 10)

        try:
            parsed, results = search(query, _metadata, _embeddings, _client, k=k)
            self._json_response(200, {
                "query": query,
                "parsed": {
                    "semantic_query": parsed.semantic_query,
                    "positive_title_anchors": parsed.positive_title_anchors,
                    "negative_title_anchors": parsed.negative_title_anchors,
                    "hard_filters": {
                        "cast_includes": parsed.hard_filters.cast_includes,
                        "director": parsed.hard_filters.director,
                        "year_min": parsed.hard_filters.year_min,
                        "year_max": parsed.hard_filters.year_max,
                        "genres_include": parsed.hard_filters.genres_include,
                        "genres_exclude": parsed.hard_filters.genres_exclude,
                        "original_language": parsed.hard_filters.original_language,
                        "runtime_min": parsed.hard_filters.runtime_min,
                        "runtime_max": parsed.hard_filters.runtime_max,
                    },
                },
                "results": results,
            })
        except Exception as e:
            self._json_response(500, {"error": f"internal error: {str(e)}"})

    def _serve_frontend(self):
        html_path = os.path.join(os.path.dirname(__file__), "index.html")
        try:
            with open(html_path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except FileNotFoundError:
            self._json_response(404, {"error": "index.html not found"})

    def _json_response(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def log_message(self, format, *args):
        print(f"[API] {args[0]}")


def main():
    parser = argparse.ArgumentParser(description="Movie Recommendation API")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print(f"Starting API server on http://localhost:{args.port}")
    server = HTTPServer(("", args.port), RecommendHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
