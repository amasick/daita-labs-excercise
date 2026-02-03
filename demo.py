#!/usr/bin/env python3
"""
Simple demonstration of the Vector Similarity Search Engine
"""
import numpy as np
from vector_search import BruteForceIndex, LSHIndex, cosine_similarity

def main():
    print("=" * 80)
    print("Vector Similarity Search Engine - Demo")
    print("=" * 80)
    
    # Generate sample data
    print("\n1. Generating sample dataset...")
    np.random.seed(42)
    
    # Create 1000 vectors of dimension 128
    num_vectors = 1000
    dimension = 128
    
    # Create some clustered vectors for more interesting results
    vectors = []
    vector_ids = []
    
    # Create 5 clusters
    num_clusters = 5
    cluster_centers = np.random.randn(num_clusters, dimension)
    cluster_centers = cluster_centers / np.linalg.norm(cluster_centers, axis=1, keepdims=True)
    
    for i in range(num_vectors):
        cluster_id = i % num_clusters
        center = cluster_centers[cluster_id]
        vector = center + np.random.randn(dimension) * 0.3
        vector = vector / np.linalg.norm(vector)  # Normalize
        vectors.append(vector)
        vector_ids.append(f"vec_{i:04d}")
    
    vectors = np.array(vectors)
    print(f"   Created {num_vectors} vectors of dimension {dimension}")
    print(f"   Organized in {num_clusters} clusters")
    
    # Build indices
    print("\n2. Building search indices...")
    
    # BruteForce
    print("   Building BruteForce index...")
    bf_index = BruteForceIndex()
    bf_index.build(vectors, vector_ids)
    
    # LSH
    print("   Building LSH index...")
    lsh_index = LSHIndex(num_tables=10, num_hyperplanes=16)
    lsh_index.build(vectors, vector_ids)
    
    print("   Done!")
    
    # Create query vectors
    print("\n3. Running example queries...")
    
    # Query 1: Vector similar to cluster 0
    query1 = cluster_centers[0] + np.random.randn(dimension) * 0.1
    query1 = query1 / np.linalg.norm(query1)
    
    print("\n" + "-" * 80)
    print("Query 1: Vector similar to Cluster 0")
    print("-" * 80)
    
    # BruteForce results
    bf_results = bf_index.query(query1, k=5)
    print("\nBruteForce (Exact) - Top 5 Results:")
    for i, (vid, score) in enumerate(bf_results, 1):
        print(f"  {i}. {vid}: similarity = {score:.4f}")
    
    # LSH results
    lsh_results = lsh_index.query(query1, k=5)
    print("\nLSH (Approximate) - Top 5 Results:")
    for i, (vid, score) in enumerate(lsh_results, 1):
        print(f"  {i}. {vid}: similarity = {score:.4f}")
    
    # Compare
    bf_ids = [vid for vid, _ in bf_results]
    lsh_ids = [vid for vid, _ in lsh_results]
    overlap = len(set(bf_ids).intersection(set(lsh_ids)))
    print(f"\nOverlap: {overlap}/5 results match between BruteForce and LSH")
    
    # Query 2: Random vector
    query2 = np.random.randn(dimension)
    query2 = query2 / np.linalg.norm(query2)
    
    print("\n" + "-" * 80)
    print("Query 2: Random Vector")
    print("-" * 80)
    
    # BruteForce results
    bf_results = bf_index.query(query2, k=5)
    print("\nBruteForce (Exact) - Top 5 Results:")
    for i, (vid, score) in enumerate(bf_results, 1):
        print(f"  {i}. {vid}: similarity = {score:.4f}")
    
    # LSH results
    lsh_results = lsh_index.query(query2, k=5)
    print("\nLSH (Approximate) - Top 5 Results:")
    for i, (vid, score) in enumerate(lsh_results, 1):
        print(f"  {i}. {vid}: similarity = {score:.4f}")
    
    # Compare
    bf_ids = [vid for vid, _ in bf_results]
    lsh_ids = [vid for vid, _ in lsh_results]
    overlap = len(set(bf_ids).intersection(set(lsh_ids)))
    print(f"\nOverlap: {overlap}/5 results match between BruteForce and LSH")
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)
    print("\nKey Observations:")
    print("  - LSH provides approximate results that are often very close to exact")
    print("  - Trade-off between speed (LSH) and accuracy (BruteForce)")
    print("  - For large datasets, LSH offers significant performance benefits")
    print()

if __name__ == "__main__":
    main()