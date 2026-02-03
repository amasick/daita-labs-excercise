#!/usr/bin/env python3
"""
Evaluation Script for Vector Similarity Search Engine
Compares BruteForce exact search vs LSH approximate search
"""
import numpy as np
import json
import time
from pathlib import Path
from vector_search import BruteForceIndex, LSHIndex, compute_recall

def load_data():
    """Load vectors, queries, and ground truth data."""
    data_dir = Path("data")
    
    # Load vectors
    vectors = np.load(data_dir / "syndata-vectors" / "vectors.npy")
    vector_ids = np.load(data_dir / "syndata-vectors" / "vector_ids.npy", allow_pickle=True).tolist()
    
    # Load queries
    queries = np.load(data_dir / "syndata-queries" / "queries.npy")
    query_ids = np.load(data_dir / "syndata-queries" / "query_ids.npy", allow_pickle=True).tolist()
    
    # Load ground truth
    with open(data_dir / "syndata-queries" / "ground_truth.json", 'r') as f:
        ground_truth = json.load(f)
    
    return vectors, vector_ids, queries, query_ids, ground_truth

def evaluate_index(index, queries, query_ids, ground_truth, index_name):
    """
    Evaluate an index on queries with ground truth.
    
    Returns:
        Dictionary with evaluation metrics
    """
    recall_10_list = []
    recall_50_list = []
    recall_100_list = []
    latency_list = []
    
    print(f"\nEvaluating {index_name}...")
    
    for i, (query, query_id) in enumerate(zip(queries[:10], query_ids[:10])):
        if query_id not in ground_truth:
            continue
        
        # Query the index and measure time
        start_time = time.time()
        results = index.query(query, k=100)
        end_time = time.time()
        
        latency_ms = (end_time - start_time) * 1000
        latency_list.append(latency_ms)
        
        # Extract retrieved IDs
        retrieved_ids = [vid for vid, score in results]
        
        # Get ground truth IDs
        gt_ids = ground_truth[query_id]["vector_ids"]
        
        # Compute recall at different k values
        recall_10 = compute_recall(retrieved_ids, gt_ids, k=10)
        recall_50 = compute_recall(retrieved_ids, gt_ids, k=50)
        recall_100 = compute_recall(retrieved_ids, gt_ids, k=100)
        
        recall_10_list.append(recall_10)
        recall_50_list.append(recall_50)
        recall_100_list.append(recall_100)
        
        print(f"  Query {i+1}/10: R@10={recall_10:.3f}, R@50={recall_50:.3f}, R@100={recall_100:.3f}, Latency={latency_ms:.2f}ms")
    
    # Compute averages
    results = {
        "recall_10": np.mean(recall_10_list),
        "recall_50": np.mean(recall_50_list),
        "recall_100": np.mean(recall_100_list),
        "avg_latency_ms": np.mean(latency_list),
        "std_latency_ms": np.std(latency_list),
    }
    
    return results

def main():
    print("=" * 80)
    print("Vector Similarity Search Engine - Evaluation")
    print("=" * 80)
    
    # Load data
    print("\n1. Loading data...")
    vectors, vector_ids, queries, query_ids, ground_truth = load_data()
    print(f"   Loaded {len(vectors)} vectors of dimension {vectors.shape[1]}")
    print(f"   Loaded {len(queries)} queries")
    print(f"   Ground truth available for {len(ground_truth)} queries")
    
    # Build BruteForce index
    print("\n2. Building BruteForce Index...")
    start_time = time.time()
    bf_index = BruteForceIndex()
    bf_index.build(vectors, vector_ids)
    bf_build_time = time.time() - start_time
    print(f"   Built in {bf_build_time:.4f}s")
    
    # Build LSH index
    print("\n3. Building LSH Index...")
    start_time = time.time()
    lsh_index = LSHIndex(num_tables=10, num_hyperplanes=16)
    lsh_index.build(vectors, vector_ids)
    lsh_build_time = time.time() - start_time
    print(f"   Built in {lsh_build_time:.4f}s (tables=10, hyperplanes=16)")
    
    # Evaluate BruteForce
    print("\n4. Evaluating on 10 queries with ground truth...")
    bf_results = evaluate_index(bf_index, queries, query_ids, ground_truth, "BruteForce")
    
    # Evaluate LSH
    lsh_results = evaluate_index(lsh_index, queries, query_ids, ground_truth, "LSH")
    
    # Print comparison table
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print()    
    print(f"{'Method':<20} {'Recall@10':<12} {'Recall@50':<12} {'Recall@100':<12} {'Avg Latency (ms)':<18}")
    print("-" * 80)
    print(f"{'BruteForce (Exact)':<20} {bf_results['recall_10']:<12.3f} {bf_results['recall_50']:<12.3f} {bf_results['recall_100']:<12.3f} {bf_results['avg_latency_ms']:<18.2f}")
    print(f"{'LSH (Approximate)':<20} {lsh_results['recall_10']:<12.3f} {lsh_results['recall_50']:<12.3f} {lsh_results['recall_100']:<12.3f} {lsh_results['avg_latency_ms']:<18.2f}")
    print()    
    # Performance summary
    print("=" * 80)
    print("PERFORMANCE SUMMARY")
    print("=" * 80)
    print()    
    print(f"Build Time:")
    print(f"  - BruteForce: {bf_build_time:.4f}s")
    print(f"  - LSH:        {lsh_build_time:.4f}s")
    print()    
    speedup = bf_results['avg_latency_ms'] / lsh_results['avg_latency_ms']
    print(f"Query Performance:")
    print(f"  - LSH is {speedup:.1f}x faster than BruteForce")
    print(f"  - LSH achieves {lsh_results['recall_100']*100:.1f}% recall@100")
    print(f"  - LSH achieves {lsh_results['recall_50']*100:.1f}% recall@50")
    print(f"  - LSH achieves {lsh_results['recall_10']*100:.1f}% recall@10")
    print()    
    print("Trade-off Analysis:")
    print(f"  - Speed: LSH is {speedup:.1f}x faster")
    print(f"  - Accuracy: LSH achieves {lsh_results['recall_100']*100:.1f}% of exact results at k=100")
    print(f"  - Memory: LSH uses additional memory for hash tables")
    print()    
    print("=" * 80)
    
if __name__ == "__main__":
    main()