import os
import uvicorn
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import hashlib
import time

from config import (
    COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY, get_bt_gk_map_path, get_third_tag_name
)
from loader import (
    build_sku_query, load_dictionaries,
    load_bt_gk_map, build_descriptions, build_umbrella_from_training
)
from embedder import load_model, load_reranker, embed_dictionary_incremental, embed_queries
from matcher import tag_all_skus
from classifier import ZeroShotClassifier
from qdrant_manager import QdrantManager
from qdrant_client import QdrantClient

app = FastAPI(title="PickMe SKU Tagger API")

# --- Persistent State ---
MODEL = None
RERANKER = None
CLASSIFIERS = {}
QDRANT_MANAGERS = {}
SHARED_QDRANT_CLIENT = None
DICTIONARIES = {} # {domain: {key: [keywords]}}
EMBEDDINGS_CACHE = {}  # {domain: {dict_key: {"hash": str, "embeddings": np.ndarray}}}

# --- API Security ---
API_KEY = "bismillah"

class SKUInput(BaseModel):
    name: str
    description: str
    category: Optional[str] = ""

class TagRequest(BaseModel):
    skus: List[SKUInput]
    dict_gk: Optional[List[str]] = None
    dict_bt: Optional[List[str]] = None
    dict_third_tag: Optional[List[str]] = None
    dict_region: Optional[List[str]] = None   # Compatibility with older apps script
    dict_category: Optional[List[str]] = None # Compatibility with older apps script
    bt_gk_map: Optional[List[Dict[str, str]]] = None
    domain: str = "food"
    api_key: str

class SyncRequest(BaseModel):
    domain: str
    dict_gk: List[str]
    dict_bt: List[str]
    dict_third_tag: List[str]
    bt_gk_map: List[Dict[str, str]]
    api_key: str

@app.on_event("startup")
async def startup_event():
    global MODEL, RERANKER, CLASSIFIERS, QDRANT_MANAGERS, SHARED_QDRANT_CLIENT
    MODEL = load_model()
    try:
        from config import USE_RERANKER
        if USE_RERANKER:
            RERANKER = load_reranker()
    except Exception as e:
        print(f"Warning: Could not load reranker: {e}")
        RERANKER = None

    # Create shared Qdrant client for all domains
    from config import QDRANT_STORAGE_PATH
    os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
    SHARED_QDRANT_CLIENT = QdrantClient(path=QDRANT_STORAGE_PATH, prefer_grpc=False)

    for domain in ["food", "market"]:
        try:
            QDRANT_MANAGERS[domain] = QdrantManager(domain, client=SHARED_QDRANT_CLIENT)
            # Try to load local data if available
            bt_gk_map = load_bt_gk_map(get_bt_gk_map_path(domain))
            descriptions = build_descriptions(domain, bt_gk_map=bt_gk_map)
            umbrella = build_umbrella_from_training(domain)
            descriptions["bt_to_gk_umbrella"] = umbrella

            CLASSIFIERS[domain] = ZeroShotClassifier(
                MODEL, domain, descriptions,
                cache_dir="cache",
                training_data_path=f"data/{domain}/training_data.csv"
            )

            # Load dictionaries if they exist
            try:
                DICTIONARIES[domain] = load_dictionaries(domain)
            except Exception:
                DICTIONARIES[domain] = {}
        except Exception as e:
            print(f"Warning: Could not fully initialize domain '{domain}': {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """Properly close the shared Qdrant client on shutdown."""
    global SHARED_QDRANT_CLIENT
    if SHARED_QDRANT_CLIENT:
        try:
            SHARED_QDRANT_CLIENT.close()
            print("Closed shared Qdrant client")
        except Exception as e:
            print(f"Warning: Error closing Qdrant client: {e}")

def get_content_hash(data: List[str]) -> str:
    return hashlib.md5("|".join(data).encode()).hexdigest()

def get_dict_hash(d: List[Dict[str, str]]) -> str:
    content = "|".join([f"{k}:{v}" for row in d for k, v in row.items()])
    return hashlib.md5(content.encode()).hexdigest()

@app.get("/status")
async def status():
    status_info = {}
    for domain in ["food", "market"]:
        status_info[domain] = {
            "classifier_ready": domain in CLASSIFIERS,
            "trained": CLASSIFIERS[domain]._trained if domain in CLASSIFIERS else False,
            "dictionaries": list(DICTIONARIES.get(domain, {}).keys())
        }
    return status_info

@app.post("/sync_dicts")
async def sync_dicts(req: SyncRequest):
    if req.api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    domain = req.domain
    if domain not in ["food", "market"]:
         raise HTTPException(status_code=400, detail="Invalid domain")

    global DICTIONARIES, EMBEDDINGS_CACHE, CLASSIFIERS, QDRANT_MANAGERS

    third_tag_key = "region" if domain == "food" else "category"

    DICTIONARIES[domain] = {
        "gk": req.dict_gk,
        "bt": req.dict_bt,
        third_tag_key: req.dict_third_tag
    }

    # Build BT-GK Map dict for descriptions
    bt_gk_map_dict = {}
    for entry in req.bt_gk_map:
        bt = entry.get("BasicType", entry.get("basictype", "")).strip()
        gks = entry.get("GenericKeywords", entry.get("generic keywords", "")).strip()
        if bt and gks:
            bt_gk_map_dict[bt] = [k.strip() for k in gks.split(",") if k.strip()]

    # Re-build descriptions and re-initialize classifier
    bt_descriptions = {}
    for bt in req.dict_bt:
        if bt and bt_gk_map_dict:
            keywords = bt_gk_map_dict.get(bt, [])[:8]
            bt_descriptions[bt] = f"{bt}: {', '.join(keywords)}" if keywords else bt
        elif bt:
            bt_descriptions[bt] = bt

    third_tag_descriptions = {tt: tt for tt in req.dict_third_tag if tt}

    descriptions = {
        "bt_descriptions": bt_descriptions,
        "third_tag_descriptions": third_tag_descriptions,
        "third_tag_overrides": {},
        "bt_to_gk_umbrella": build_umbrella_from_training(domain)
    }

    CLASSIFIERS[domain] = ZeroShotClassifier(
        MODEL, domain, descriptions,
        cache_dir="cache",
        training_data_path=f"data/{domain}/training_data.csv"
    )

    # Pre-calculate dictionary embeddings
    if domain not in EMBEDDINGS_CACHE:
        EMBEDDINGS_CACHE[domain] = {}

    for key in ["gk", "bt", third_tag_key]:
        keywords = DICTIONARIES[domain][key]
        curr_hash = get_content_hash(keywords)
        embs = embed_dictionary_incremental(CLASSIFIERS[domain]._active_model, domain, key, keywords)
        EMBEDDINGS_CACHE[domain][key] = {"hash": curr_hash, "embeddings": embs}
        
        if key == "gk":
             QDRANT_MANAGERS[domain].upsert_tags(
                 tags=keywords,
                 dense_embs=embs["dense"],
                 sparse_embs=embs["sparse"],
                 dict_type="gk"
             )

    return {"message": f"Dictionaries and Classifier for {domain} synced successfully."}

@app.post("/tag")
async def tag_endpoint(req: TagRequest):
    global EMBEDDINGS_CACHE, DICTIONARIES, QDRANT_MANAGERS, RERANKER

    if req.api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    domain = req.domain
    if domain not in ["food", "market"]:
        raise HTTPException(status_code=400, detail="Invalid domain")
    
    if domain not in CLASSIFIERS or domain not in QDRANT_MANAGERS:
        # Try a last minute initialization if possible
        try:
            if domain not in QDRANT_MANAGERS:
                QDRANT_MANAGERS[domain] = QdrantManager(domain)
            
            if domain not in CLASSIFIERS:
                bt_gk_map = load_bt_gk_map(get_bt_gk_map_path(domain))
                descriptions = build_descriptions(domain, bt_gk_map=bt_gk_map)
                umbrella = build_umbrella_from_training(domain)
                descriptions["bt_to_gk_umbrella"] = umbrella
                CLASSIFIERS[domain] = ZeroShotClassifier(
                    MODEL, domain, descriptions,
                    cache_dir="cache",
                    training_data_path=f"data/{domain}/training_data.csv"
                )
        except Exception as e:
            print(f"Error initializing classifier or qdrant for {domain}: {e}")
            raise HTTPException(status_code=500, detail=f"Classifier/Qdrant for {domain} not initialized")

    start_time = time.time()

    classifier = CLASSIFIERS[domain]
    third_tag_key = "region" if domain == "food" else "category"

    # 1. Resolve Dictionaries
    req_dicts = {
        "gk": req.dict_gk,
        "bt": req.dict_bt,
        third_tag_key: req.dict_third_tag or req.dict_region or req.dict_category
    }
    
    # Use provided dicts or fall back to DICTIONARIES or load from disk
    active_dicts = {}
    for key in ["gk", "bt", third_tag_key]:
        if req_dicts.get(key):
            active_dicts[key] = req_dicts[key]
        elif domain in DICTIONARIES and key in DICTIONARIES[domain]:
            active_dicts[key] = DICTIONARIES[domain][key]
        else:
            # Fallback to loading from disk if not synced and not in request
            try:
                if not DICTIONARIES.get(domain):
                    DICTIONARIES[domain] = load_dictionaries(domain)
                active_dicts[key] = DICTIONARIES[domain][key]
            except Exception:
                raise HTTPException(status_code=400, detail=f"Dictionary '{key}' missing for domain '{domain}'")

    # 2. Process Embeddings (Dictionary embeddings cache remains for third tag / bt)
    if domain not in EMBEDDINGS_CACHE:
        EMBEDDINGS_CACHE[domain] = {}

    dict_embeddings = {}
    for key, keywords in active_dicts.items():
        curr_hash = get_content_hash(keywords)
        if key in EMBEDDINGS_CACHE[domain] and EMBEDDINGS_CACHE[domain][key]["hash"] == curr_hash:
            dict_embeddings[key] = EMBEDDINGS_CACHE[domain][key]["embeddings"]
        else:
            embs = embed_dictionary_incremental(classifier._active_model, domain, key, keywords)
            EMBEDDINGS_CACHE[domain][key] = {"hash": curr_hash, "embeddings": embs}
            dict_embeddings[key] = embs

            # Upsert GK to Qdrant if it's new
            if key == "gk":
                QDRANT_MANAGERS[domain].upsert_tags(
                    tags=keywords,
                    dense_embs=embs["dense"],
                    sparse_embs=embs["sparse"],
                    dict_type="gk"
                )

    # 4. Process SKUs
    queries = []
    for sku in req.skus:
        row = {
            COL_NAME: sku.name,
            COL_DESCRIPTION: sku.description,
            COL_INPUT_CATEGORY: sku.category
        }
        queries.append(build_sku_query(pd.Series(row), COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY))

    # 5. Embed SKU Queries
    query_embeddings = embed_queries(classifier._active_model, queries, domain=domain)

    # 6. Run Matcher
    sku_names = [s.name for s in req.skus]
    sku_descriptions = [s.description for s in req.skus]
    sku_categories = [s.category for s in req.skus]

    # embed_queries returns {"dense": [...], "sparse": [...]}
    # Convert to list of dicts for matcher
    query_embs_list = [{"dense": query_embeddings["dense"][i], "sparse": query_embeddings["sparse"][i]} for i in range(len(req.skus))]

    tag_results = tag_all_skus(
        sku_names=sku_names,
        sku_categories=sku_categories,
        query_embeddings=query_embs_list,
        qdrant_manager=QDRANT_MANAGERS[domain],
        reranker=RERANKER,
        classifier=classifier,
        sku_descriptions=sku_descriptions
    )

    elapsed = time.time() - start_time
    return {
        "results": tag_results,
        "summary": {
            "total": len(req.skus),
            "elapsed_seconds": round(elapsed, 2),
            "domain": domain
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
