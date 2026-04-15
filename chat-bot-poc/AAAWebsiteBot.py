import os
import re
import sys
import time
import json
import argparse
import hashlib
import urllib.parse
import torch
from collections import deque
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

import ssl
import requests
from requests.adapters import HTTPAdapter

from bs4 import BeautifulSoup
from PIL import Image
from io import BytesIO

import tldextract
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel

# ---- Milvus ----
from pymilvus import (
    MilvusClient,
    connections,
    Collection,
    FieldSchema, CollectionSchema, DataType,
    utility
)
# ---------------------------
# Config & Utilities
# ---------------------------


EMBED_MODEL =  "openai/clip-vit-base-patch32"
EMBED_DIM = 512
COLLECTION_NAME = "aaa_website"
MILVUS_URI = "http://localhost:19530"
MAX_PAGES = 250
WEBSITE_URL = "https://cluballiance.aaa.com"

USER_AGENT = "Mozilla/5.0 (compatible; WebVectorBot/1.0; +https://yourdomain.example/bot)"
REQUEST_TIMEOUT = 20

# To Create an SSL context that ignores certificate verification
class SSLAdapter(HTTPAdapter):
    def __init__(self, ssl_context=None, **kwargs):
        self.ssl_context = ssl_context
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        if self.ssl_context is not None:
            kwargs['ssl_context'] = self.ssl_context
        return super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, *args, **kwargs):
        if self.ssl_context is not None:
            kwargs['ssl_context'] = self.ssl_context
        return super().proxy_manager_for(*args, **kwargs)


def hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text

def chunk_text(text: str, max_tokens: int = 512) -> List[str]:
    if not text:
        return []
    # heuristic: ~4 chars per token
    max_chars = max_tokens * 4
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        segment = text[start:end]
        last_period = segment.rfind(". ")
        if last_period > int(0.6 * len(segment)):
            end = start + last_period + 2
            segment = text[start:end]
        chunks.append(segment.strip())
        start = end
    return [c for c in chunks if c]

def is_same_domain(start_url: str, target_url: str) -> bool:
    s = tldextract.extract(start_url)
    t = tldextract.extract(target_url)
    return (s.registered_domain == t.registered_domain)

# ---------------------------
# Data Structures
# ---------------------------

@dataclass
class TextChunkDoc:
    id: str
    page_url: str
    title: Optional[str]
    chunk: str
    chunk_index: int

@dataclass
class ImageDoc:
    id: str
    asset_url: str    # direct image URL
    page_url: str     # page containing the image
    alt: Optional[str]
    caption: Optional[str]

# ---------------------------
# Crawling & Extraction
# ---------------------------

class WebCrawler:
    def __init__(self, start_url: str, max_pages: int = 250, respect_domain: bool = True, sleep_sec: float = 0.5):
        self.start_url = start_url
        self.max_pages = max_pages
        self.respect_domain = respect_domain
        self.sleep_sec = sleep_sec
        self.visited = set()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.session.mount("https://", SSLAdapter(ssl_context=ssl._create_unverified_context()))

    def fetch(self, url: str) -> Optional[str]:
        try:
            resp = self.session.get(url, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 200 and "text/html" in resp.headers.get("Content-Type", ""):
                return resp.text
        except requests.exceptions.SSLError as e:
            print(f"[SSL ERROR] {url}: {e}")
        except Exception as e:
            print(f"[ERROR] {url}: {e}")
        return None

    def crawl(self) -> List[Tuple[str, str]]:
        queue = deque([self.start_url])
        pages = []
        while queue and len(pages) < self.max_pages:
            url = queue.popleft()
            if url in self.visited:
                continue
            self.visited.add(url)

            html = self.fetch(url)
            if not html:
                continue

            pages.append((url, html))
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.find_all("a", href=True):
                href = urllib.parse.urljoin(url, a["href"])
                if self.respect_domain and not is_same_domain(self.start_url, href):
                    continue
                # Skip non-HTML common file types
                if any(href.lower().endswith(ext) for ext in [".pdf", ".zip", ".jpg", ".jpeg", ".png", ".gif", ".css", ".js"]):
                    continue
                if "#" in href:
                    href = href.split("#")[0]
                queue.append(href)

            time.sleep(self.sleep_sec)
        return pages

class ContentExtractor:
    def parse_page(self, url: str, html: str) -> Tuple[List[TextChunkDoc], List[ImageDoc]]:
        soup = BeautifulSoup(html, "html.parser")

        # Title
        title = None
        if soup.title and soup.title.string:
            title = clean_text(soup.title.string)

        # Clean noise
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        for tag_name in ["nav", "footer", "header", "aside"]:
            for tag in soup.find_all(tag_name):
                tag.decompose()

        texts = []
        for elem in soup.find_all(["h1","h2","h3","h4","h5","h6","p","li"]):
            t = clean_text(elem.get_text(separator=" ", strip=True))
            if t and len(t) > 20:
                texts.append(t)

        page_text = " ".join(texts)
        chunks = chunk_text(page_text, max_tokens=512)

        text_docs = []
        for i, chunk in enumerate(chunks):
            doc_id = f"text-{hash_text(url)}-{i}"
            text_docs.append(TextChunkDoc(id=doc_id, page_url=url, title=title, chunk=chunk, chunk_index=i))

        image_docs = []
        for img in soup.find_all("img"):
            src = img.get("src")
            if not src:
                continue
            img_url = urllib.parse.urljoin(url, src)
            alt = img.get("alt")
            caption = None
            parent = img.parent
            if parent and parent.name == "figure":
                cap = parent.find("figcaption")
                if cap:
                    caption = clean_text(cap.get_text(separator=" ", strip=True))
            img_id = f"img-{hash_text(img_url)}"
            image_docs.append(ImageDoc(id=img_id, asset_url=img_url, page_url=url, alt=alt, caption=caption))

        return text_docs, image_docs

# ---------------------------
# Embedding
# ---------------------------
from transformers import CLIPModel, CLIPProcessor
import torch
import numpy as np

class ClipEmbedder:
    def __init__(self,  model_name: str = EMBED_MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = CLIPModel.from_pretrained(
            model_name
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            model_name
        )

    def embed_texts(self, texts):
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.get_text_features(**inputs)  # Returns BaseModelOutputWithPooling
        
        # Extract the pooled output tensor
        text_features = outputs if isinstance(outputs, torch.Tensor) else outputs.pooler_output
        text_features = torch.nn.functional.normalize(text_features, p=2, dim=-1)

        return text_features.cpu().numpy().astype("float32")

    def embed_images(self, images):
        inputs = self.processor(
            images=images,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)  # Returns BaseModelOutputWithPooling
        
        # Extract the pooled output tensor
        image_features = outputs if isinstance(outputs, torch.Tensor) else outputs.pooler_output
        image_features = torch.nn.functional.normalize(image_features, p=2, dim=-1)

        return image_features.cpu().numpy().astype("float32")
# ---------------------------
# Milvus helpers
# ---------------------------

def ensure_collection(collection_name: str, dim: int = 512, metric_type: str = "IP") -> Collection:
    """
    Create the Milvus collection if it does not exist. Uses a single FloatVector field 'embedding'.
    """
    try:
        client = MilvusClient(
        uri=MILVUS_URI,
        token="root:Milvus"
        )    
        client.drop_collection(collection_name=collection_name)        
        print(f"Dropped existing collection: {collection_name}")
    except Exception as e:
            print(f"No existing collection to drop or error: {e}")

    if utility.has_collection(collection_name):
        col = Collection(collection_name)
        return col

    fields = [
        FieldSchema(name="doc_id", dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=128),
        FieldSchema(name="kind", dtype=DataType.VARCHAR, max_length=16),                 # 'text' or 'image'
        FieldSchema(name="page_url", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="asset_url", dtype=DataType.VARCHAR, max_length=2048),          # image URL or same as page_url for text
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),                           # -1 for images
        FieldSchema(name="alt", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="caption", dtype=DataType.VARCHAR, max_length=5000),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(fields=fields, description="Website text+image embeddings (CLIP)")

    col = Collection(name=collection_name, schema=schema)

    # Build ANN index
    index_params = {
        "index_type": "HNSW",
        "params": {"M": 8, "efConstruction": 128},
        "metric_type": metric_type  # 'IP' (cosine on normalized) or 'L2'
    }
    col.create_index(field_name="embedding", index_params=index_params)
    col.load()
    return col


def categorize_content(page_url: str, title: Optional[str], text: str) -> str:
    """Very small heuristic classifier to bucket pages into categories.
    Returns one of: 'membership', 'plans', 'services', 'general'.
    """
    s = " ".join([page_url or "", (title or ""), (text or "")]).lower()
    if re.search(r"\b(member|membership|join|renew|signup)\b", s):
        return "membership"
    if re.search(r"\b(plan|pricing|price|cost|tier|level|subscription)\b", s):
        return "pricing"
    if re.search(r"\b(service|services|repair|roadside|claims|support|appointment)\b", s):
        return "services"
    return "general"

def upsert_records(col: Collection, records: List[Dict]):
    """
    Insert data into Milvus in batches of 10 records. For simplicity, we insert (doc_id, kind, page_url, asset_url, title, chunk_index, alt, caption, embedding).
    """
    if not records:
        return

    batch_size = 10
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]

        # Arrange in columnar format for Milvus insert
        doc_id = [r["doc_id"] for r in batch]
        kind = [r.get("kind") for r in batch]
        page_url = [r.get("page_url") for r in batch]
        asset_url = [r.get("asset_url") for r in batch]
        title = [r.get("title") for r in batch]
        chunk_index = [int(r.get("chunk_index", -1)) for r in batch]
        alt = [r.get("alt") for r in batch]
        caption = [r.get("caption", "")[:2319] for r in batch]  # Truncate to max length
        embedding = [r["embedding"] for r in batch]

        col.insert([doc_id, kind, page_url, asset_url, title, chunk_index, alt, caption, embedding])
    
    col.flush()

def search_milvus(col: Collection, query_vec: np.ndarray, k: int = 5, filter_expr: Optional[str] = None, metric_type: str = "IP"):
    # You can tune search params for HNSW with ef
    search_params = {"metric_type": metric_type, "params": {"ef": 128}}
    results = col.search(
        data=[query_vec.tolist()], anns_field="embedding", param=search_params,
        limit=k, expr=filter_expr, output_fields=["doc_id", "kind", "page_url", "asset_url", "title", "chunk_index", "alt", "caption"]
    )
    return results[0]

# ---------------------------
# Image download helper
# ---------------------------

def download_image(session: requests.Session, url: str) -> Optional[Image.Image]:
    try:
        print(f"[INFO] Attempting to download image from URL: {url}")
        resp = session.get(url, timeout=REQUEST_TIMEOUT)
        print(f"[INFO] Response status code: {resp.status_code}")
        if resp.status_code == 200 and "image" in resp.headers.get("Content-Type", ""):
            print(f"[INFO] Successfully downloaded image from URL: {url}")
            return Image.open(BytesIO(resp.content)).convert("RGB")
        else:
            print(f"[WARNING] Unable to download image: {url}. Response status: {resp.status_code}, Content-Type: {resp.headers.get('Content-Type', '')}")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Request failed for image URL: {url}. Error: {e}")
    except Exception as e:
        print(f"[ERROR] Failed to process image from URL: {url}. Error: {e}")
    return None

# ---------------------------
# Main pipeline
# ---------------------------

def build_and_write_to_milvus(
    start_url: str,
    max_pages: int,
    collection_name: str = "aaa_website",
    model_name: str = EMBED_MODEL,
    metric_type: str = "IP"
):
    # Crawl
    crawler = WebCrawler(start_url=start_url, max_pages=max_pages)
    extractor = ContentExtractor()

    # Now instantiate the embedder (model downloads will go through your session)
    embedder = ClipEmbedder(model_name=model_name)

    pages = crawler.crawl()
    print(f"[INFO] Crawled {len(pages)} pages")

    text_docs_all: List[TextChunkDoc] = []
    image_docs_all: List[ImageDoc] = []

    for url, html in pages:
        text_docs, image_docs = extractor.parse_page(url, html)
        text_docs_all.extend(text_docs)
        image_docs_all.extend(image_docs)

    print(f"[INFO] Extracted {len(text_docs_all)} text chunks and {len(image_docs_all)} image refs")

    # Prepare per-category Milvus collections
    categories = ["membership", "pricing", "services", "general"]
    cols: Dict[str, Collection] = {}
    for cat in categories:
        cname = f"{collection_name}_{cat}"
        cols[cat] = ensure_collection(collection_name=cname, dim=EMBED_DIM, metric_type=metric_type)

    # Bucket text docs by category
    text_buckets: Dict[str, List[TextChunkDoc]] = {c: [] for c in categories}
    for doc in text_docs_all:
        cat = categorize_content(doc.page_url, doc.title, doc.chunk)
        if cat not in text_buckets:
            cat = "general"
        text_buckets[cat].append(doc)

    # ---- Embed & upsert text per category ----
    for cat, docs in text_buckets.items():
        if not docs:
            print(f"[INFO] No text docs for category '{cat}'")
            continue
        text_chunks = [d.chunk for d in docs]
        text_vecs = embedder.embed_texts(text_chunks)
        print(f"[INFO] Text embeddings for '{cat}' shape: {text_vecs.shape}")

        text_records = []
        for doc, vec in zip(docs, text_vecs):
            text_records.append({
                "doc_id": doc.id,
                "kind": "text",
                "page_url": doc.page_url,
                "asset_url": doc.page_url,
                "title": doc.title or "",
                "chunk_index": doc.chunk_index,
                "alt": "",
                "caption": (doc.chunk or "")[:1024],
                "embedding": vec.tolist(),
            })
        upsert_records(cols[cat], text_records)
        print(f"[INFO] Upserted {len(text_records)} text records to Milvus collection: {collection_name}_{cat}")

    # ---- Embed & upsert images per category ----
    # Download images and bucket by category
    img_objs_by_cat: Dict[str, List[Image.Image]] = {c: [] for c in categories}
    img_docs_by_cat: Dict[str, List[ImageDoc]] = {c: [] for c in categories}
    for img_doc in image_docs_all:
        img = download_image(crawler.session, img_doc.asset_url)
        if not img:
            continue
        cat = categorize_content(img_doc.page_url, None, img_doc.caption or "")
        if cat not in img_objs_by_cat:
            cat = "general"
        img_objs_by_cat[cat].append(img)
        img_docs_by_cat[cat].append(img_doc)

    any_images = False
    for cat in categories:
        img_objs = img_objs_by_cat.get(cat, [])
        if not img_objs:
            print(f"[INFO] No images for category '{cat}'")
            continue
        any_images = True
        img_vecs = embedder.embed_images(img_objs)
        print(f"[INFO] Image embeddings for '{cat}' shape: {img_vecs.shape}")

        image_records = []
        for doc, vec in zip(img_docs_by_cat[cat], img_vecs):
            image_records.append({
                "doc_id": doc.id,
                "kind": "image",
                "page_url": doc.page_url,
                "asset_url": doc.asset_url,
                "title": "",
                "chunk_index": -1,
                "alt": doc.alt or "",
                "caption": (doc.caption or "")[:1024],
                "embedding": vec.tolist(),
            })
        upsert_records(cols[cat], image_records)
        print(f"[INFO] Upserted {len(image_records)} image records to Milvus collection: {collection_name}_{cat}")

    if not any_images:
        print("[INFO] No images embedded (none downloaded or unsupported content type).")

    print(f"[DONE] Data written to Milvus collections with prefix: {collection_name}_<category>")

def connect_milvus(milvus_host: Optional[str], milvus_port: Optional[str], milvus_uri: Optional[str], milvus_token: Optional[str]):
    """
    Flexible connector: either host/port (local Milvus) OR uri/token (Zilliz Cloud).
    """
    if milvus_uri:
        # Example: https://<cluster endpoint>:443
        print(f"[INFO] Connecting to Milvus via URI: {milvus_uri}")
        connections.connect(alias="default", uri=milvus_uri, token=milvus_token)
    else:
        host = milvus_host or "127.0.0.1"
        port = milvus_port or "19530"
        print(f"[INFO] Connecting to Milvus at {host}:{port}")
        connections.connect(alias="default", host=host, port=port)

def run_search(collection_name: str, query: str, model_name: str = EMBED_MODEL, top_k: int = 5, kind: Optional[str] = None):
    """
    Search across all category-specific collections (membership, pricing, services, general).
    Aggregates results from all collections and returns top_k overall matches ranked by score.
    """
    categories = ["membership", "pricing", "services", "general"]
    embedder = ClipEmbedder(model_name=model_name)
    qvec = embedder.embed_texts([query])[0]  # CLIP text encoder
    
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
            # Each result is a Hit object with .entity and .distance
            for hit in res:
                all_results.append({
                    "category": cat,
                    "hit": hit,
                    "score": float(hit.distance)
                })
        except Exception as e:
            print(f"[WARNING] Could not search collection {cname}: {e}")
    
    # Sort by score (descending) and take top_k
    all_results.sort(key=lambda x: x["score"], reverse=True)
    top_results = all_results[:top_k]
    
    print("Top matches across all categories:")
    for i, result in enumerate(top_results, 1):
        hit = result["hit"]
        fields = hit.entity
        score = result["score"]
        category = result["category"]
        print(f"{i}. [category={category}] score={score:.4f} kind={fields.get('kind')} page={fields.get('page_url')}")
        if fields.get('kind') == "text":
            # chunk saved in 'caption'
            print(f"   text_chunk: {fields.get('caption')[:200]}...")
        else:
            print(f"   image_url: {fields.get('asset_url')} alt: {fields.get('alt')}")


def main():
    parser = argparse.ArgumentParser(description="Crawl a website, embed text+images with CLIP, and write to Milvus (collection 'aaa_website').")
    parser.add_argument("--start-url",  help="Seed URL to crawl")
    parser.add_argument("--max-pages", type=int, default=MAX_PAGES, help="Max pages to crawl")
    parser.add_argument("--collection-name", default="aaa_website", help="Milvus collection name (default: aaa_website)")
    parser.add_argument("--crawl", default="False", help="If 'True', perform crawling and writing to Milvus")

    # Milvus connection options
    parser.add_argument("--milvus-host", help="Milvus host (local)", default=None)
    parser.add_argument("--milvus-port", help="Milvus port (local)", default=None)
    parser.add_argument("--milvus-uri", help="Milvus/Zilliz Cloud URI, e.g., https://<cluster>:443", default=None)
    parser.add_argument("--milvus-token", help="Token or 'username:password' for Zilliz Cloud", default=None)

    # Search convenience
    parser.add_argument("--search", help="Optional text query to run after writing")
    parser.add_argument("--search-kind", choices=["text", "image"], help="Filter results by kind")

    args = parser.parse_args()

    connect_milvus(args.milvus_host, args.milvus_port, args.milvus_uri, args.milvus_token)
    if(args.start_url is None) :
        start_url =WEBSITE_URL
    else:
        start_url = args.start_url
    if (args.crawl == "True"):
        build_and_write_to_milvus(
            start_url=start_url,
            max_pages=args.max_pages,
            collection_name=args.collection_name,
            model_name=EMBED_MODEL,
            metric_type="IP"   # 'IP' works well with normalized vectors for cosine similarity
    )

    if args.search:
        run_search(args.collection_name, args.search, model_name=EMBED_MODEL, top_k=5, kind=args.search_kind)
    

if __name__ == "__main__":
    main()
