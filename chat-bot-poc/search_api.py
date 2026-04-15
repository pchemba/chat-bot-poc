"""
Flask REST API for searching the categorized Milvus vector database.
"""

import os
import sys
from typing import List, Dict, Optional
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np

# Import from AAAWebsiteBot
from pymilvus import Collection
from AAAWebsiteBot import (
    ClipEmbedder,
    search_milvus,
    connect_milvus,
    EMBED_MODEL,
    MILVUS_URI,
)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global state
embedder = None
categories = ["membership", "pricing", "services", "general"]
COLLECTION_PREFIX = "aaa_website"


def init_embedder():
    """Initialize the CLIP embedder on first use."""
    global embedder
    if embedder is None:
        embedder = ClipEmbedder(model_name=EMBED_MODEL)


@app.route("/api/search", methods=["GET", "POST"])
def search():
    """
    Search across all category collections.
    
    Query parameters:
    - q: search query (required)
    - top_k: number of results (default: 10)
    - kind: filter by 'text' or 'image' (optional)
    - collection_name: base collection name (default: 'aaa_website')
    
    Returns JSON with array of results, each containing:
    - category: membership, pricing, services, or general
    - kind: 'text' or 'image'
    - score: relevance score
    - page_url: URL to the page
    - asset_url: URL to image (for images) or page_url (for text)
    - title: page title
    - text_snippet: text content (for text results)
    - alt: alt text (for images)
    """
    # Get query parameters
    if request.method == "POST":
        data = request.get_json() or {}
        query = data.get("q") or data.get("query")
        top_k = data.get("top_k", 10)
        kind = data.get("kind")
        collection_name = data.get("collection_name", COLLECTION_PREFIX)
    else:
        query = request.args.get("q")
        top_k = request.args.get("top_k", default=10, type=int)
        kind = request.args.get("kind")
        collection_name = request.args.get("collection_name", COLLECTION_PREFIX)
    
    if not query:
        return jsonify({"error": "Missing required parameter: q"}), 400
    
    try:
        init_embedder()
        qvec = embedder.embed_texts([query])[0]
        
        expr = None
        if kind in ("text", "image"):
            expr = f'kind == "{kind}"'
        
        all_results = []
        
        # Search each category collection
        for cat in categories:
            cname = f"{collection_name}_{cat}"
            try:
                col = Collection(cname)
                col.load()
                res = search_milvus(col, qvec, k=top_k, filter_expr=expr)
                
                for hit in res:
                    fields = hit.entity
                    all_results.append({
                        "category": cat,
                        "hit": hit,
                        "score": float(hit.distance),
                        "fields": fields
                    })
            except Exception as e:
                # Collection may not exist, skip silently
                pass
        
        # Sort by score (descending) and take top_k
        all_results.sort(key=lambda x: x["score"], reverse=True)
        top_results = all_results[:top_k]
        
        # Format results for JSON response
        formatted_results = []
        for result in top_results:
            fields = result["fields"]
            item = {
                "category": result["category"],
                "kind": fields.get("kind"),
                "score": result["score"],
                "page_url": fields.get("page_url"),
                "asset_url": fields.get("asset_url"),
                "title": fields.get("title") or "Untitled",
            }
            
            if fields.get("kind") == "text":
                item["text_snippet"] = fields.get("caption", "")[:300]
            else:
                item["alt"] = fields.get("alt") or ""
            
            formatted_results.append(item)
        
        return jsonify({
            "query": query,
            "count": len(formatted_results),
            "results": formatted_results
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/categories", methods=["GET"])
def get_categories():
    """Get list of available categories."""
    return jsonify({"categories": categories})


@app.route("/", methods=["GET"])
def index():
    """Serve the search UI."""
    return app.send_static_file("search_ui.html")


@app.route("/static/<path:filename>", methods=["GET"])
def serve_static(filename):
    """Serve static files."""
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    return app.send_from_directory(static_dir, filename)


if __name__ == "__main__":
    # Connect to Milvus
    try:
        connect_milvus(
            milvus_host="127.0.0.1",
            milvus_port="19530",
            milvus_uri=None,
            milvus_token=None
        )
    except Exception as e:
        print(f"Warning: Could not connect to Milvus: {e}")
    
    # Start Flask app
    print("Starting Flask API server on http://localhost:5000")
    print("Open http://localhost:5000 in your browser")
    app.run(host="0.0.0.0", port=5000, debug=True)
