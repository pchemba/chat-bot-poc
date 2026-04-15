"""
Flask REST API for searching the categorized Milvus vector database.
"""

import os
import re
import sys
import json
from typing import List, Dict, Optional
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import requests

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
GENESYS_API_URL = os.environ.get("GENESYS_API_URL")
GENESYS_API_KEY = os.environ.get("GENESYS_API_KEY")
GENESYS_CONFIDENCE_THRESHOLD = 0.95  # Threshold below which we consider handing off to agent


def init_embedder():
    """Initialize the CLIP embedder on first use."""
    global embedder
    if embedder is None:
        embedder = ClipEmbedder(model_name=EMBED_MODEL)


def is_agent_transfer_requested(query: str, payload: Dict) -> bool:
    if payload.get("request_agent") or payload.get("human_requested") or payload.get("transfer_to_agent"):
        return True

    query_lower = (query or "").lower()
    return bool(re.search(r"\b(talk to (an )?(agent|human|person)|agent|human|live person|customer service|support rep|someone who can help)\b", query_lower))


def build_genesys_payload(query: str, confidence: float, results: List[Dict], context: Dict) -> Dict:
    return {
        "query": query,
        "confidence": confidence,
        "results": results,
        "context": context,
        "handoff_reason": "low_confidence" if confidence < GENESYS_CONFIDENCE_THRESHOLD else "agent_requested",
    }


def call_genesys_api(payload: Dict) -> Dict:
    if not GENESYS_API_URL or not GENESYS_API_KEY:
        return {
            "status": "error",
            "message": "Genesys API configuration is not set. Please set GENESYS_API_URL and GENESYS_API_KEY.",
        }

    headers = {
        "Authorization": f"Bearer {GENESYS_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(GENESYS_API_URL, headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        return {"status": "success", "data": response.json()}
    except requests.RequestException as e:
        error_payload = {}
        if getattr(e, "response", None) is not None:
            try:
                error_payload = e.response.json()
            except ValueError:
                error_payload = {"text": e.response.text}

        return {
            "status": "error",
            "message": str(e),
            "response": error_payload,
            "status_code": getattr(getattr(e, "response", None), "status_code", None),
        }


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
        context = data.get("context", {}) or {}
        agent_request = is_agent_transfer_requested(query, data)
    else:
        query = request.args.get("q")
        top_k = request.args.get("top_k", default=10, type=int)
        kind = request.args.get("kind")
        collection_name = request.args.get("collection_name", COLLECTION_PREFIX)
        context = {}
        agent_request = bool(request.args.get("request_agent") or request.args.get("human_requested"))
    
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
        
        confidence = float(top_results[0]["score"]) if top_results else 0.0
        handoff = confidence < GENESYS_CONFIDENCE_THRESHOLD or agent_request
        print("handoff decision:", {
            "confidence": confidence,
            "threshold": GENESYS_CONFIDENCE_THRESHOLD,
            "agent_request": agent_request,
            "handoff": handoff

        })
        genesys_response = None

        response_payload = {
            "query": query,
            "confidence": confidence,
            "agent_requested": agent_request,
            "count": len(formatted_results),
            "results": formatted_results,
            "handoff": handoff,
        }

        if handoff:
            genesys_payload = build_genesys_payload(query, confidence, formatted_results, context)
            genesys_response = call_genesys_api(genesys_payload)
            response_payload["genesys_response"] = genesys_response
            print("Genesys API response:", genesys_response)


            
        return jsonify(response_payload)
    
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
