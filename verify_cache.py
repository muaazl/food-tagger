import os
import sys
import numpy as np
from unittest.mock import MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

from embedder import embed_dictionary, embed_queries
from classifier import ZeroShotClassifier
from config import CACHE_DIR

# Mock model
model = MagicMock()
model.encode.return_value = np.random.rand(1, 1024)

# Test embed_dictionary
print("Testing embed_dictionary...")
embed_dictionary(model, "food", "gk", ["apple", "banana"])
embed_dictionary(model, "market", "gk", ["hammer", "drill"])

# Test embed_queries
print("Testing embed_queries...")
embed_queries(model, ["query1"], "food")
embed_queries(model, ["query2"], "market")

# Test ZeroShotClassifier
print("Testing ZeroShotClassifier...")
descriptions = {
    "bt_descriptions": {"bt1": "desc1"},
    "third_tag_descriptions": {"tt1": "desc1"},
    "third_tag_overrides": {},
    "bt_to_gk_umbrella": {}
}
ZeroShotClassifier(model, "food", descriptions, training_data_path="data/food/training_data.csv")
ZeroShotClassifier(model, "market", descriptions, training_data_path="data/market/training_data.csv")

print(f"\nFiles in {CACHE_DIR}:")
if os.path.exists(CACHE_DIR):
    for f in sorted(os.listdir(CACHE_DIR)):
        print(f"  {f}")
else:
    print(f"  {CACHE_DIR} does not exist")
