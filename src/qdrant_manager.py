import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct, SparseVector
from config import QDRANT_STORAGE_PATH

# Singleton QdrantClient — Qdrant's embedded (file-based) storage holds an
# exclusive lock on its folder, so only ONE QdrantClient instance may open
# it at a time. All QdrantManager objects share this single client.
_SHARED_CLIENT: QdrantClient | None = None

def _get_shared_client() -> QdrantClient:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None:
        os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
        _SHARED_CLIENT = QdrantClient(path=QDRANT_STORAGE_PATH)
    return _SHARED_CLIENT

class QdrantManager:
    def __init__(self, domain: str, client=None):
        self.domain = domain
        self.collection_name = f"{domain}_tags"
        
        if client is None:
            os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
            self.client = QdrantClient(path=QDRANT_STORAGE_PATH, prefer_grpc=False)
            self._owns_client = True
        else:
            self.client = client
            self._owns_client = False
        
        self._ensure_collection()

    def close(self):
        """Close the Qdrant client connection if we own it."""
        if self._owns_client and self.client:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def _ensure_collection(self):
        if not self.client.collection_exists(self.collection_name):
            print(f"  [Qdrant] Creating collection '{self.collection_name}'...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": VectorParams(
                        size=1024,  # BGE-M3 dimension
                        distance=Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams()
                }
            )

    def upsert_tags(self, tags: list[str], dense_embs: list, sparse_embs: list, dict_type: str, metadata_list: list = None):
        """
        Upsert dictionary tags into Qdrant.
        sparse_embs should be a list of dicts with 'indices' and 'values' from BGE-M3.
        """
        if not tags:
            return

        points = []
        for i, (tag, dense, sparse) in enumerate(zip(tags, dense_embs, sparse_embs)):
            # Unique ID based on tag and dict_type to allow updates
            import hashlib
            point_id = hashlib.md5(f"{self.domain}_{dict_type}_{tag}".encode()).hexdigest()
            
            payload = {
                "tag": tag,
                "dict_type": dict_type,
                "domain": self.domain
            }
            if metadata_list and i < len(metadata_list):
                payload.update(metadata_list[i])

            sparse_vector = None
            if sparse and len(sparse) > 0:
                # BGE-M3 returns lexical_weights as a dict {word_id: weight}
                # Qdrant expects lists of indices and values
                indices = list(sparse.keys())
                values = list(sparse.values())
                # cast to int / float to be safe
                indices = [int(idx) for idx in indices]
                values = [float(v) for v in values]
                sparse_vector = SparseVector(indices=indices, values=values)
            else:
                sparse_vector = SparseVector(indices=[], values=[])

            points.append(PointStruct(
                id=point_id,
                vector={
                    "dense": dense.tolist() if hasattr(dense, 'tolist') else dense,
                    "sparse": sparse_vector
                },
                payload=payload
            ))

        # Batch upsert
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i:i+batch_size]
            )
        print(f"  [Qdrant] Upserted {len(points)} points for {dict_type} dictionary.")

    def search_hybrid(self, dense_query: list, sparse_query: dict, limit: int = 50, filter_dict_type: str = None) -> list:
        """
        Perform a hybrid search (returns Qdrant ScoredPoint objects).
        Note: We will do RRF fusion in the matcher later.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        query_filter = None
        if filter_dict_type:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="dict_type",
                        match=MatchValue(value=filter_dict_type)
                    )
                ]
            )

        sparse_indices = [int(idx) for idx in sparse_query.keys()]
        sparse_values = [float(v) for v in sparse_query.values()]
        
        # Dense search
        dense_results = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_query,
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        ).points

        # Sparse search
        sparse_results = []
        if sparse_indices:
            sparse_results = self.client.query_points(
                collection_name=self.collection_name,
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using="sparse",
                query_filter=query_filter,
                limit=limit,
                with_payload=True
            ).points

        return dense_results, sparse_results
