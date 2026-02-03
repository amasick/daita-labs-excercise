#!/usr/bin/env python3
"""
Vector Similarity Search Engine
Implements exact and approximate nearest neighbor search for high-dimensional vectors
"""
import numpy as np
from collections import defaultdict
import time

def cosine_similarity(v1, v2):
    """
    Compute cosine similarity between two vectors.
    For normalized vectors, this is simply the dot product.
    
    Args:
        v1: First vector (numpy array)
        v2: Second vector (numpy array)
    
    Returns:
        Cosine similarity score (float)
    """
    return np.dot(v1, v2)

def batch_cosine_similarity(query_vector, vectors):
    """
    Compute cosine similarity between a query vector and multiple vectors.
    
    Args:
        query_vector: Query vector (numpy array, shape: [dim])
        vectors: Matrix of vectors (numpy array, shape: [num_vectors, dim])
    
    Returns:
        Array of similarity scores (numpy array, shape: [num_vectors])
    """
    return np.dot(vectors, query_vector)


class BruteForceIndex:
    """
    Exact nearest neighbor search using brute-force cosine similarity.
    Computes similarity with all vectors in the database.
    """
    
    def __init__(self):
        self.vectors = None
        self.vector_ids = None
        self.dimension = None
        
    def build(self, vectors, vector_ids):
        """
        Build the index from vectors.
        
        Args:
            vectors: Matrix of vectors (numpy array, shape: [num_vectors, dim])
            vector_ids: List of vector identifiers
        """
        self.vectors = np.array(vectors)
        self.vector_ids = vector_ids
        self.dimension = self.vectors.shape[1]
        
    def query(self, query_vector, k=10):
        """
        Find top-k nearest neighbors using exact search.
        
        Args:
            query_vector: Query vector (numpy array)
            k: Number of neighbors to return
        
        Returns:
            List of tuples (vector_id, similarity_score), sorted by similarity (highest first)
        """
        # Compute similarity with all vectors
        similarities = batch_cosine_similarity(query_vector, self.vectors)
        
        # Get top-k indices
        top_k_indices = np.argsort(similarities)[::-1][:k]
        
        # Return results as list of (vector_id, score) tuples
        results = [
            (self.vector_ids[idx], float(similarities[idx]))
            for idx in top_k_indices
        ]
        
        return results


class LSHIndex:
    """
    Approximate nearest neighbor search using Locality Sensitive Hashing (LSH).
    Uses random hyperplane method for cosine similarity.
    
    Key Idea:
    - Generate random hyperplanes
    - Hash vectors based on which side of hyperplanes they fall on
    - Similar vectors will hash to the same buckets with high probability
    - Use multiple hash tables to improve recall
    """
    
    def __init__(self, num_tables=10, num_hyperplanes=16):
        """
        Initialize LSH index.
        
        Args:
            num_tables: Number of hash tables (more tables = better recall, slower query)
            num_hyperplanes: Number of hyperplanes per table (more = more precise buckets)
        """
        self.num_tables = num_tables
        self.num_hyperplanes = num_hyperplanes
        self.hash_tables = []
        self.hyperplanes = []
        self.vectors = None
        self.vector_ids = None
        self.dimension = None
        
    def _generate_hyperplanes(self, dimension):
        """
        Generate random hyperplanes for hashing.
        
        Args:
            dimension: Dimensionality of vectors
        
        Returns:
            Random unit vectors (numpy array, shape: [num_hyperplanes, dimension])
        """
        # Generate random vectors
        hyperplanes = np.random.randn(self.num_hyperplanes, dimension)
        # Normalize to unit vectors
        norms = np.linalg.norm(hyperplanes, axis=1, keepdims=True)
        hyperplanes = hyperplanes / norms
        return hyperplanes
    
    def _hash_vector(self, vector, hyperplanes):
        """
        Hash a vector using the given hyperplanes.
        
        Args:
            vector: Vector to hash (numpy array)
            hyperplanes: Hyperplanes to use (numpy array)
        
        Returns:
            Hash signature as a tuple of bits
        """
        # Compute dot products with hyperplanes
        projections = np.dot(hyperplanes, vector)
        # Convert to binary signature (1 if positive, 0 if negative)
        hash_bits = tuple((projections > 0).astype(int))
        return hash_bits
    
    def build(self, vectors, vector_ids):
        """
        Build the LSH index from vectors.
        
        Args:
            vectors: Matrix of vectors (numpy array, shape: [num_vectors, dim])
            vector_ids: List of vector identifiers
        """
        self.vectors = np.array(vectors)
        self.vector_ids = vector_ids
        self.dimension = self.vectors.shape[1]
        
        # Create multiple hash tables
        for _ in range(self.num_tables):
            # Generate random hyperplanes for this table
            hyperplanes = self._generate_hyperplanes(self.dimension)
            self.hyperplanes.append(hyperplanes)
            
            # Create hash table (dictionary mapping hash -> list of vector indices)
            hash_table = defaultdict(list)
            
            # Hash all vectors and add to table
            for idx, vector in enumerate(self.vectors):
                hash_signature = self._hash_vector(vector, hyperplanes)
                hash_table[hash_signature].append(idx)
            
            self.hash_tables.append(hash_table)
    
    def query(self, query_vector, k=10):
        """
        Find approximate top-k nearest neighbors using LSH.
        
        Args:
            query_vector: Query vector (numpy array)
            k: Number of neighbors to return
        
        Returns:
            List of tuples (vector_id, similarity_score), sorted by similarity (highest first)
        """
        # Collect candidate indices from all hash tables
        candidate_indices = set()
        
        for hyperplanes, hash_table in zip(self.hyperplanes, self.hash_tables):
            # Hash the query vector
            query_hash = self._hash_vector(query_vector, hyperplanes)
            
            # Get candidates from this hash table
            if query_hash in hash_table:
                candidate_indices.update(hash_table[query_hash])
        
        # If no candidates found, fall back to random sampling
        if len(candidate_indices) == 0:
            # Sample some random vectors
            candidate_indices = set(np.random.choice(
                len(self.vectors), 
                min(k * 10, len(self.vectors)), 
                replace=False
            ))
        
        # Compute exact similarities for candidates
        candidate_indices = list(candidate_indices)
        candidate_vectors = self.vectors[candidate_indices]
        similarities = batch_cosine_similarity(query_vector, candidate_vectors)
        
        # Get top-k from candidates
        top_k_positions = np.argsort(similarities)[::-1][:k]
        
        # Return results as list of (vector_id, score) tuples
        results = [
            (self.vector_ids[candidate_indices[pos]], float(similarities[pos]))
            for pos in top_k_positions
        ]
        
        return results


def compute_recall(retrieved_ids, ground_truth_ids, k):
    """
    Compute recall@k metric.
    
    Args:
        retrieved_ids: List of retrieved vector IDs
        ground_truth_ids: List of ground truth vector IDs
        k: Number of top results to consider
    
    Returns:
        Recall score (float between 0 and 1)
    """
    retrieved_set = set(retrieved_ids[:k])
    ground_truth_set = set(ground_truth_ids[:k])
    
    if len(ground_truth_set) == 0:
        return 0.0
    
    intersection = retrieved_set.intersection(ground_truth_set)
    recall = len(intersection) / len(ground_truth_set)
    
    return recall
