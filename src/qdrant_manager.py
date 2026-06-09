import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams, PointStruct, SparseVector
from config import QDRANT_STORAGE_PATH

class QdrantManager:
    def __init__(self, domain: str):
        self.domain = domain
        self.collection_name = f"{domain}_tags"
        
        os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
        self.client = QdrantClient(path=QDRANT_STORAGE_PATH)
        
        self._ensure_collection()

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
