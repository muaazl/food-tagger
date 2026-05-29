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
    COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY,
)
from loader import build_sku_query, load_descriptions
from embedder import load_model, embed_dictionary, embed_queries
from matcher import tag_all_skus, _build_bt_gk_index
from classifier import ZeroShotClassifier

app = FastAPI(title="PickMe SKU Tagger API")

# --- Persistent State ---
MODEL = None
CLASSIFIERS = {}
EMBEDDINGS_CACHE = {}  # {dict_key: {"hash": str, "embeddings": np.ndarray, "keywords": list}}
BT_GK_INDEX_CACHE = {"hash": "", "index": {}}

# --- API Security ---
API_KEY = "bismillah" # User should change this

class SKUInput(BaseModel):
    name: str
    description: str
    category: Optional[str] = ""

class TagRequest(BaseModel):
    skus: List[SKUInput]
    dict_gk: List[str]
    dict_bt: List[str]
    dict_third_tag: List[str]
    bt_gk_map: List[Dict[str, str]] # List of {"BasicType": "...", "GenericKeywords": "..."}
    domain: str = "food"
    api_key: str

@app.on_event("startup")
async def startup_event():
    global MODEL, CLASSIFIERS
    MODEL = load_model()
    CLASSIFIERS = {
        "food": ZeroShotClassifier(MODEL, "food", load_descriptions("food"), cache_dir="cache", training_data_path="data/food/training_data.csv"),
        "market": ZeroShotClassifier(MODEL, "market", load_descriptions("market"), cache_dir="cache", training_data_path="data/market/training_data.csv")
    }

def get_content_hash(data: List[str]) -> str:
    return hashlib.md5("".join(data).encode()).hexdigest()

def get_dict_hash(d: List[Dict[str, str]]) -> str:
    content = "".join([f"{k}:{v}" for row in d for k, v in row.items()])
    return hashlib.md5(content.encode()).hexdigest()

@app.post("/tag")
async def tag_endpoint(req: TagRequest):
    if req.api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    if req.domain not in CLASSIFIERS:
        raise HTTPException(status_code=400, detail="Invalid domain")
    
    start_time = time.time()
    global EMBEDDINGS_CACHE, BT_GK_INDEX_CACHE

    classifier = CLASSIFIERS[req.domain]

    # 1. Process Dictionaries & Embeddings with memory caching
    dicts = {
        "gk": req.dict_gk,
        "bt": req.dict_bt,
        "third_tag": req.dict_third_tag
    }
    
    dict_embeddings = {}
    for key, keywords in dicts.items():
        curr_hash = get_content_hash(keywords)
        if key in EMBEDDINGS_CACHE and EMBEDDINGS_CACHE[key]["hash"] == curr_hash:
            dict_embeddings[key] = EMBEDDINGS_CACHE[key]["embeddings"]
        else:
            embs = embed_dictionary(MODEL, key, keywords)
            EMBEDDINGS_CACHE[key] = {"hash": curr_hash, "embeddings": embs, "keywords": keywords}
            dict_embeddings[key] = embs

    # 2. Build BT->GK Index with memory caching
    bt_gk_hash = get_dict_hash(req.bt_gk_map)
    gk_hash = get_content_hash(req.dict_gk)
    combined_hash = f"{bt_gk_hash}_{gk_hash}"

    if BT_GK_INDEX_CACHE["hash"] == combined_hash:
        bt_gk_index = BT_GK_INDEX_CACHE["index"]
    else:
        bt_gk_map_dict = {}
        for entry in req.bt_gk_map:
            # Fallback to lowercased keys if exact match fails
            bt = entry.get("BasicType", entry.get("basictype", "")).strip()
            gks = entry.get("GenericKeywords", entry.get("generic keywords", "")).strip()
            if bt and gks:
                bt_gk_map_dict[bt] = [k.strip() for k in gks.split(",") if k.strip()]
        
        bt_gk_index = _build_bt_gk_index(bt_gk_map_dict, dicts["gk"])
        BT_GK_INDEX_CACHE["hash"] = combined_hash
        BT_GK_INDEX_CACHE["index"] = bt_gk_index

    # 3. Process SKUs
    sku_data = []
    queries = []
    for sku in req.skus:
        row = {
            COL_NAME: sku.name,
            COL_DESCRIPTION: sku.description,
            COL_INPUT_CATEGORY: sku.category
        }
        sku_data.append(row)
        queries.append(build_sku_query(pd.Series(row), COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY))

    # 4. Embed SKU Queries
    query_embeddings = embed_queries(MODEL, queries)

    # 5. Run Matcher
    sku_names = [s.name for s in req.skus]
    sku_descriptions = [s.description for s in req.skus]
    sku_categories = [s.category for s in req.skus]

    # Note: We need to update tag_all_skus to accept descriptions
    tag_results = tag_all_skus(
        sku_names, sku_categories,
        query_embeddings, dict_embeddings, dicts,
        bt_gk_index=bt_gk_index,
        classifier=classifier,
        sku_descriptions=sku_descriptions # New param
    )

    elapsed = time.time() - start_time
    return {
        "results": tag_results,
        "summary": {
            "total": len(req.skus),
            "elapsed_seconds": round(elapsed, 2)
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
