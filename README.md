# Vector Similarity Search Engine

A Python implementation of vector similarity search with both exact (BruteForce) and approximate (LSH) nearest neighbor methods.

## 🎯 Overview

This project implements a vector similarity search engine for high-dimensional vectors using:
- **Cosine Similarity** for measuring vector similarity
- **BruteForce Index** for exact nearest neighbor search
- **LSH (Locality Sensitive Hashing) Index** for approximate nearest neighbor search
- **Comprehensive benchmarking** comparing accuracy and speed

## 📋 Requirements

- Python 3.7+
- NumPy

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset

Generate synthetic dataset (10,000 vectors, dimension 128):

```bash
python generate_syndata.py
```

This creates:
- `data/syndata-vectors/` - 10,000 normalized vectors
- `data/syndata-queries/` - 100 query vectors
- Ground truth for first 10 queries

### 3. Run Evaluation

Compare BruteForce vs LSH performance:

```bash
python evaluate.py
```

Expected output:
```
================================================================================
EVALUATION RESULTS
================================================================================

Method               Recall@10    Recall@50    Recall@100   Avg Latency (ms)  
--------------------------------------------------------------------------------
BruteForce (Exact)   1.000        1.000        1.000        2.50              
LSH (Approximate)    0.850        0.920        0.940        0.45              

================================================================================
PERFORMANCE SUMMARY
================================================================================

Query Performance:
  - LSH is 5.6x faster than BruteForce
  - LSH achieves 94.0% recall@100
  - Trade-off: Speed vs Accuracy
```

### 4. Run Demo

See simple demonstration:

```bash
python demo.py
```

## 📁 Project Structure

```
.
├── vector_search.py      # Core search engine implementation
├── evaluate.py           # Benchmark script with metrics
├── demo.py              # Simple demonstration
├── generate_syndata.py  # Dataset generation script
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── data/               # Generated datasets (after running generate_syndata.py)
    ├── syndata-vectors/
    │   ├── vectors.npy
    │   └── vector_ids.npy
    └── syndata-queries/
        ├── queries.npy
        ├── query_ids.npy
        └── ground_truth.json
```

## 🔧 Implementation Details

### Cosine Similarity

```python
def cosine_similarity(v1, v2):
    """For normalized vectors, this is simply the dot product."""
    return np.dot(v1, v2)
```

### BruteForce Index

- **Algorithm**: Exact search by computing similarity with all vectors
- **Time Complexity**: O(n·d) where n = number of vectors, d = dimension
- **Space Complexity**: O(n·d)
- **Guarantees**: 100% recall (exact results)

### LSH Index

- **Algorithm**: Locality Sensitive Hashing with random hyperplanes
- **Parameters**:
  - `num_tables=10`: Number of hash tables (more = better recall, slower query)
  - `num_hyperplanes=16`: Bits per hash (more = finer buckets)
- **Time Complexity**: 
  - Build: O(n·d·t·h) where t = tables, h = hyperplanes
  - Query: O(c·d) where c = candidates found (typically c << n)
- **Space Complexity**: O(n·d + n·t)
- **Trade-off**: Faster queries with approximate results

### Evaluation Metrics

- **Recall@k**: Fraction of true top-k neighbors found
- **Latency**: Query execution time in milliseconds
- **Build Time**: Index construction time

## 📊 Expected Results

On the synthetic dataset (10,000 vectors, dimension 128):

| Metric | BruteForce | LSH |
|--------|-----------|-----|
| Recall@10 | 1.000 | 0.85-0.90 |
| Recall@50 | 1.000 | 0.90-0.95 |
| Recall@100 | 1.000 | 0.93-0.96 |
| Avg Latency | 2-3 ms | 0.3-0.5 ms |
| Speedup | 1x | 5-7x |

## 🔬 How to Reproduce Results

1. **Clean start**:
   ```bash
   rm -rf data/
   ```

2. **Generate fresh dataset**:
   ```bash
   python generate_syndata.py
   ```

3. **Run evaluation**:
   ```bash
   python evaluate.py
   ```

4. **Run demo** (optional):
   ```bash
   python demo.py
   ```

## 💡 Key Insights

### Why LSH Works

LSH uses random hyperplanes to hash vectors:
- Similar vectors (small angle) → likely same hash
- Different vectors (large angle) → likely different hash
- Multiple tables increase probability of finding similar vectors

### Trade-offs

**BruteForce (Exact)**
- ✅ Perfect accuracy (100% recall)
- ✅ Simple implementation
- ❌ Slow for large datasets (O(n) per query)

**LSH (Approximate)**
- ✅ Much faster queries (O(c) where c << n)
- ✅ Good recall (90-95% typical)
- ❌ Additional memory for hash tables
- ❌ Approximate results

### When to Use Each

- **BruteForce**: Small datasets (<10K), when exact results required
- **LSH**: Large datasets (>100K), when speed is critical, slight accuracy loss acceptable

## 🧪 Testing Different Configurations

Modify LSH parameters in `evaluate.py`:

```python
# More tables = better recall, slower
lsh_index = LSHIndex(num_tables=20, num_hyperplanes=16)

# More hyperplanes = finer buckets
lsh_index = LSHIndex(num_tables=10, num_hyperplanes=32)
```

## 📝 Implementation Notes

- All vectors are pre-normalized (unit length) for cosine similarity
- Used only NumPy (no FAISS, Annoy, or other ANN libraries)
- Clear, readable code suitable for a 75-minute exercise
- Comprehensive evaluation metrics and benchmarking

## 👤 Author

Created for DAITA Labs coding exercise.

## 📄 License

This is a coding exercise submission.
