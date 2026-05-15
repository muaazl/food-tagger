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
    COL_NAME, COL_DESCRIPTION, COL_CATEGORY,
)
from loader import build_sku_query
from embedder import load_model, embed_dictionary, embed_queries
from matcher import tag_all_skus, _build_bt_gk_index

app = FastAPI(title="PickMe SKU Tagger API")

# --- Persistent State ---
MODEL = None
EMBEDDINGS_CACHE = {}  # {dict_key: {"hash": str, "embeddings": np.ndarray, "keywords": list}}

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
    dict_region: List[str]
    bt_gk_map: List[Dict[str, str]] # List of {"basictype": "...", "generic keywords": "..."}
    api_key: str

@app.on_event("startup")
async def startup_event():
    global MODEL
    MODEL = load_model()

def get_content_hash(data: List[str]) -> str:
    return hashlib.md5("".join(data).encode()).hexdigest()

@app.post("/tag")
async def tag_endpoint(req: TagRequest):
    if req.api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    start_time = time.time()

    # 1. Process Dictionaries & Embeddings
    dicts = {
        "gk": req.dict_gk,
        "bt": req.dict_bt,
        "region": req.dict_region
    }
    
    # Mapping for internal consistency
    bt_gk_map_dict = {}
    for entry in req.bt_gk_map:
        bt = entry.get("basictype", "").strip()
        gks = entry.get("generic keywords", "").strip()
        if bt and gks:
            bt_gk_map_dict[bt] = [k.strip() for k in gks.split(",") if k.strip()]

    dict_embeddings = {}
    for key, keywords in dicts.items():
        # Using the existing embed_dictionary but we'll modify it to handle list input
        # For now, let's just use it. We'll modify embedder.py next.
        dict_embeddings[key] = embed_dictionary(
            MODEL, key, keywords
        )

    # 2. Build BT->GK Index
    bt_gk_index = _build_bt_gk_index(bt_gk_map_dict, dicts["gk"])

    # 3. Process SKUs
    sku_data = []
    queries = []
    for sku in req.skus:
        row = {
            COL_NAME: sku.name,
            COL_DESCRIPTION: sku.description,
            COL_CATEGORY: sku.category
        }
        sku_data.append(row)
        queries.append(build_sku_query(pd.Series(row), COL_NAME, COL_DESCRIPTION, COL_CATEGORY))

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
