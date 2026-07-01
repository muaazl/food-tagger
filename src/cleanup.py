#!/usr/bin/env python3
"""
Cleanup script to remove stale Qdrant locks and cache.
Run this if you get "Storage folder is already accessed by another instance" errors.
"""

import os
import shutil
import glob
from pathlib import Path

def cleanup_qdrant_storage():
    """Remove Qdrant storage lock files and force a fresh start."""
    qdrant_path = "data/qdrant"
    
    if not os.path.exists(qdrant_path):
        print(f"✓ {qdrant_path} does not exist")
        return
    
    # Remove lock files and snapshots
    lock_files = glob.glob(os.path.join(qdrant_path, "**/.lock"), recursive=True)
    for lock_file in lock_files:
        try:
            os.remove(lock_file)
            print(f"✓ Removed lock file: {lock_file}")
        except Exception as e:
            print(f"✗ Could not remove {lock_file}: {e}")
    
    # Remove entire Qdrant directory for complete reset
    try:
        shutil.rmtree(qdrant_path)
        print(f"✓ Removed entire Qdrant storage directory: {qdrant_path}")
    except Exception as e:
        print(f"✗ Could not remove Qdrant storage: {e}")
        return False
    
    return True

def cleanup_embeddings_cache(domain=None):
    """Clear embeddings cache."""
    cache_path = "cache"
    
    if not os.path.exists(cache_path):
        print(f"✓ {cache_path} does not exist")
        return
    
    if domain:
        # Remove domain-specific cache
        pattern = os.path.join(cache_path, f"{domain}_*.pkl")
        files = glob.glob(pattern)
        for f in files:
            try:
                os.remove(f)
                print(f"✓ Removed cache file: {f}")
            except Exception as e:
                print(f"✗ Could not remove {f}: {e}")
    else:
        # Remove all cache (except model_hashes.json)
        for item in os.listdir(cache_path):
            if item == "model_hashes.json":
                continue
            item_path = os.path.join(cache_path, item)
            try:
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                else:
                    os.remove(item_path)
                print(f"✓ Removed: {item_path}")
            except Exception as e:
                print(f"✗ Could not remove {item_path}: {e}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Cleanup stale Qdrant locks and cache files"
    )
    parser.add_argument(
        "--qdrant",
        action="store_true",
        help="Clean up Qdrant storage (removes all Qdrant data)"
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Clean up embedding cache"
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=["food", "market"],
        help="Only clean cache for a specific domain"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Clean everything (Qdrant + all cache)"
    )
    
    args = parser.parse_args()
    
    if not any([args.qdrant, args.cache, args.all]):
        print("No cleanup options specified. Use --help for options.")
        exit(1)
    
    if args.all:
        print("🧹 Cleaning up everything...\n")
        cleanup_qdrant_storage()
        cleanup_embeddings_cache()
    else:
        if args.qdrant:
            print("🧹 Cleaning up Qdrant storage...\n")
            cleanup_qdrant_storage()
        if args.cache:
            print("🧹 Cleaning up cache...\n")
            cleanup_embeddings_cache(args.domain)
    
    print("\n✅ Cleanup complete!")
