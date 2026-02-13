# RediSearch Hybrid Vector Search - Technical Guide

## Overview

RediSearch implements **hybrid vector search** that combines vector similarity queries with traditional filtering (text, numeric, geo, tag filters). The system intelligently chooses between two execution strategies based on filter selectivity and query characteristics.

**Key Innovation**: Machine learning-based heuristics predict which execution mode will be faster, avoiding the need for manual tuning or query hints.

---

## Supported Vector Index Types

RediSearch hybrid search works with all vector index algorithms provided by the VectorSimilarity library:

### 1. **Flat (Brute Force) Index**
- **Algorithm**: Exhaustive comparison of query vector with all indexed vectors
- **Storage**: Vectors in contiguous memory blocks (configurable block size)
- **Best for**: Small datasets (< 10K vectors), high-precision requirements
- **Hybrid support**: ✅ Full (ADHOC and BATCHES modes)

### 2. **HNSW (Hierarchical Navigable Small World)**
- **Algorithm**: Graph-based approximate nearest neighbor search
- **Based on**: Modified [hnswlib](https://github.com/nmslib/hnswlib) implementation
- **Parameters**:
  - `M`: Maximum number of connections per node (graph degree)
  - `efConstruction`: Size of dynamic candidate list during construction
  - `efRuntime`: Size of dynamic candidate list during search
- **Best for**: Large datasets (100K+ vectors), good recall/performance balance
- **Hybrid support**: ✅ Full with sophisticated 20-node decision tree heuristic

### 3. **SVS (Scalable Vector Search) / Vamana**
- **Algorithm**: Intel's SVS implementation with Vamana graph algorithm
- **Features**: 
  - Advanced compression (LVQ - Learned Vector Quantization)
  - Optimized for Intel CPUs with AVX-512
  - Training-based quantization
- **Best for**: Very large datasets (1M+ vectors), memory efficiency
- **Hybrid support**: ✅ Full with simplified threshold-based heuristic

### 4. **Tiered Index**
- **Algorithm**: Two-tier architecture (frontend + backend index)
- **Configuration**: 
  - Frontend: Flat or HNSW (for recent inserts)
  - Backend: HNSW, SVS, or disk-based (for historical data)
- **Features**: Automatic migration, async garbage collection
- **Best for**: High-throughput write workloads, large scale deployments
- **Hybrid support**: ✅ Delegates to underlying index type

---

## Supported Vector Data Types

All index types support multiple data types with SIMD optimization:

| Data Type | Size | SIMD Support (x86) | SIMD Support (ARM) |
|-----------|------|-------------------|-------------------|
| `float32` | 4 bytes | SSE, AVX, AVX512 | NEON, SVE |
| `float64` | 8 bytes | SSE, AVX, AVX512 | NEON, SVE |
| `float16` | 2 bytes | F16C+AVX, AVX512FP16 | NEON_HP, SVE |
| `bfloat16` | 2 bytes | AVX2, AVX512BF16 | NEON_BF16, SVE_BF16 |
| `int8` | 1 byte | AVX512VNNI | NEON_DOTPROD, SVE |
| `uint8` | 1 byte | AVX512VNNI | NEON_DOTPROD, SVE |

---

## Distance Metrics

| Metric | Formula | Range | Use Case |
|--------|---------|-------|----------|
| **L2 (Euclidean)** | `√(Σ(qi - vi)²)` | [0, +∞) | General purpose, geometric similarity |
| **IP (Inner Product)** | `1 - Σ(qi × vi)` | [0, 2] | Normalized vectors, cosine similarity proxy |
| **Cosine** | `1 - (Σ(qi × vi))/(‖q‖‖v‖)` | [0, 2] | Text embeddings, semantic similarity |

*Note*: All metrics are formulated as distances where **smaller = more similar**

---

## Hybrid Search Execution Modes

### **Mode 1: ADHOC (Pre-filtering + Brute Force)**

#### Algorithm:
```
function ADHOC_HYBRID_SEARCH(query_vector, filters, k):
    // 1. Apply filters first
    filtered_docs = execute_filters(filters)  // e.g., 10,000 documents
    
    // 2. Compute distance for each filtered document
    results = MinHeap(capacity=k)
    for doc_id in filtered_docs:
        vector = get_vector(doc_id)
        distance = compute_distance(query_vector, vector)
        if results.size < k OR distance < results.peek_max():
            results.insert(doc_id, distance)
    
    // 3. Return top-k
    return results.get_all()
```

#### Implementation Details:
- **Function**: `computeDistances()` in [`hybrid_reader.c:159-198`](../src/iterators/hybrid_reader.c#L159-L198)
- **Distance computation**: Direct lookup via `VecSimIndex_GetDistanceFrom_Unsafe()`
- **No index traversal**: Random access to vectors by document ID
- **Heap maintenance**: Min-max heap with capacity k for top results
- **Complexity**: `O(|filtered_docs| × distance_cost)`

#### When Used:
- ✅ High filter selectivity (< 7% of index)
- ✅ Small index size (< 750K vectors)
- ✅ Small filtered result set (< 10K documents)

---

### **Mode 2: BATCHES (Iterative + Post-filtering)**

#### Algorithm:
```
function BATCHES_HYBRID_SEARCH(query_vector, filters, k):
    batch_iterator = create_batch_iterator(query_vector)
    results = MinHeap(capacity=k)
    estimated_filter_size = estimate_filter_results(filters)
    
    while results.size < k AND batch_iterator.has_next():
        // 1. Calculate adaptive batch size
        remaining = k - results.size
        batch_size = remaining × (index_size / estimated_filter_size) + 1
        
        // 2. Get next batch of top vectors (by similarity)
        batch = batch_iterator.next(batch_size)  // Already has distances!
        
        // 3. Intersect with filter results
        filter_iterator.rewind()
        for vec_result in batch:
            for filter_result in filter_iterator:
                if vec_result.doc_id == filter_result.doc_id:
                    // Match found!
                    if results.size < k OR vec_result.distance < results.peek_max():
                        results.insert(vec_result)
                    break
                else if filter_result.doc_id > vec_result.doc_id:
                    break  // No match in this batch
        
        // 4. Update selectivity estimate
        actual_matches = count_matches_in_batch(batch)
        estimated_filter_size = update_estimate(estimated_filter_size, actual_matches)
        
        // 5. Check if should switch to ADHOC
        if should_switch_to_adhoc(estimated_filter_size):
            return ADHOC_HYBRID_SEARCH(query_vector, filters, k)
    
    return results.get_all()
```

#### Implementation Details:
- **Main function**: `prepareResults()` in [`hybrid_reader.c:227-296`](../src/iterators/hybrid_reader.c#L227-L296)
- **Batch fetching**: `VecSimBatchIterator` from VectorSimilarity library
- **Intersection**: `alternatingIterate()` using two-pointer merge algorithm
- **Adaptive sizing**: Dynamically adjusts batch size based on observed selectivity
- **Early termination**: Stops when k results found
- **Dynamic switching**: Can switch to ADHOC mid-query if selectivity worse than expected
- **Complexity**: `O(num_batches × (batch_size + filter_cost))`

#### Intersection Algorithm:
```c
// Two-pointer merge (both iterators sorted by doc ID)
function alternatingIterate(vector_batch, filter_results):
    vec_ptr = vector_batch.begin()
    filter_ptr = filter_results.begin()
    
    while vec_ptr != END AND filter_ptr != END:
        if vec_ptr.doc_id == filter_ptr.doc_id:
            // Match! Add to results
            add_to_heap(vec_ptr)
            vec_ptr++
            filter_ptr++
        else if vec_ptr.doc_id < filter_ptr.doc_id:
            vec_ptr.skip_to(filter_ptr.doc_id)  // Jump ahead
        else:
            filter_ptr.skip_to(vec_ptr.doc_id)  // Jump ahead
```

#### When Used:
- ✅ Low filter selectivity (> 21% of index)
- ✅ Large index size (> 750K vectors)
- ✅ Large filtered result set (> 100K documents)
- ✅ When k is small (< 12) and can terminate early

---

## Mode Selection Heuristic

### Decision Process:

```
┌─────────────────────────────────────────────────────┐
│ 1. Estimate filter selectivity                     │
│    subset_size = child_iterator.num_estimated()    │
│    ratio = subset_size / index_size                 │
└─────────────────────────────────────────────────────┘
                        ↓
┌─────────────────────────────────────────────────────┐
│ 2. Query index-specific heuristic                  │
│    prefer_adhoc = VecSimIndex_PreferAdHocSearch(    │
│        index, subset_size, k, initial=true)         │
└─────────────────────────────────────────────────────┘
                        ↓
            ┌───────────┴───────────┐
            ↓                       ↓
    prefer_adhoc = TRUE      prefer_adhoc = FALSE
            ↓                       ↓
    Use ADHOC mode            Use BATCHES mode
```

### Heuristic Implementations:

#### **SVS/Vamana Heuristic** (Simple threshold-based)
```cpp
bool preferAdHocSearch(size_t subsetSize, size_t k) {
    double ratio = subsetSize / index_size;
    
    if (ratio < 0.07) {
        return index_size < 750000;  // Small subset: adhoc if not huge
    } else if (ratio < 0.21) {
        return index_size < 75000 || k > 12;  // Medium subset
    } else {
        return index_size < 75000;  // Large subset: rarely adhoc
    }
}
```

#### **HNSW Heuristic** (ML decision tree with 20 nodes)
- Trained on 2,000+ benchmark scenarios
- Considers: `index_size`, `ratio`, `k`, `dimension`, `M`
- Sklearn `DecisionTreeClassifier` with `max_leaf_nodes=20`
- Training script: [`HNSW_batches_clf.py`](../deps/VectorSimilarity/scripts/HNSW_batches_clf.py)

#### **Brute Force Heuristic** (ML decision tree with 10 nodes)
- Trained on 500+ benchmark scenarios
- Considers: `index_size`, `ratio`, `dimension`
- Training script: [`BF_batches_clf.py`](../deps/VectorSimilarity/scripts/BF_batches_clf.py)

### Dynamic Re-evaluation:

During BATCHES mode execution, the system can **switch to ADHOC** if:

```cpp
function reviewHybridSearchPolicy(batch_results):
    // Calculate actual selectivity from this batch
    actual_ratio = results_found / batch_size
    new_estimate = actual_ratio × index_size
    
    // Update running estimate (moving average)
    estimated_filter_size = (old_estimate + new_estimate) / 2
    
    // Re-check heuristic
    if VecSimIndex_PreferAdHocSearch(index, estimated_filter_size, k, false):
        switch_to_ADHOC()
        clear_results()
        restart_with_ADHOC()
```

This prevents wasting time on BATCHES mode when the filter is more selective than initially estimated.

---

## Key Data Structures

### **HybridIterator** ([`hybrid_reader.h:30-61`](../src/iterators/hybrid_reader.h#L30-L61))

```c
typedef struct {
    QueryIterator base;              // Base iterator interface
    
    // Index information
    VecSimIndex *index;              // Vector index (HNSW, Flat, SVS, etc.)
    size_t dimension;
    VecSimType vecType;              // float32, float16, etc.
    VecSimMetric indexMetric;        // L2, IP, Cosine
    
    // Query parameters
    KNNVectorQuery query;            // Query vector + k
    VecSimQueryParams runtimeParams; // Algorithm-specific params
    
    // Execution state
    VecSimSearchMode searchMode;     // ADHOC, BATCHES, or STANDARD_KNN
    QueryIterator *child;            // Filter iterator (non-vector filters)
    mm_heap_t *topResults;           // Min-max heap for top-k results
    
    // BATCHES mode state
    VecSimQueryReply *reply;         // Current batch results
    VecSimQueryReply_Iterator *iter; // Iterator over batch
    size_t numIterations;            // Batch count
    size_t maxBatchSize;             // Largest batch size used
    
    // Optimization flags
    bool resultsPrepared;            // Whether results computed
    bool canTrimDeepResults;         // Can ignore document scores
    
    // Timeout tracking
    TimeoutCtx timeoutCtx;
} HybridIterator;
```

### **Min-Max Heap** (from `util/minmax_heap.h`)

Used to maintain top-k results efficiently:
- Insert: O(log k)
- Peek max (worst result): O(1)
- Extract min: O(log k)
- Memory: O(k)

---

## Performance Characteristics

### **Time Complexity**

| Mode | Best Case | Average Case | Worst Case |
|------|-----------|--------------|------------|
| **ADHOC** | O(f × d) | O(f × d) | O(f × d) |
| **BATCHES** | O(b × (s + f_check)) | O(b × (s + f_check)) | O(n × f_check) |

Where:
- `f` = number of filtered documents
- `d` = distance computation cost (depends on dimension, data type, SIMD)
- `b` = number of batches fetched
- `s` = batch size
- `f_check` = filter check cost (intersection)
- `n` = total index size

### **Space Complexity**

| Component | Memory Usage |
|-----------|--------------|
| Top-k heap | O(k × result_size) |
| Batch storage | O(batch_size × vector_size) |
| Filter iterator | O(filter_state) |
| Vector index | O(n × d × type_size + index_overhead) |

### **Typical Performance**

Based on benchmarks (see VectorSimilarity `scripts/` directory):

#### **ADHOC wins when:**
```
Index: 100K vectors, Dimension: 128, K: 10
Filter selectivity: 0.1% (100 results)
→ ADHOC: ~1ms (100 distance computations)
→ BATCHES: ~5ms (fetching unnecessary batches)
```

#### **BATCHES wins when:**
```
Index: 1M vectors, Dimension: 128, K: 10
Filter selectivity: 50% (500K results)
→ ADHOC: ~2000ms (500K distance computations)
→ BATCHES: ~5ms (2 batches, early termination)
```

---

## API Usage

### **FT.HYBRID Command**

```redis
FT.HYBRID idx
  SEARCH '@text:(query) @price:[10 100]'
    YIELD_SCORE_AS text_score
  VSIM @embedding $query_vector
    KNN 2 K 10
    FILTER '@category:{electronics}'
    POLICY BATCHES
    BATCH_SIZE 100
  COMBINE RRF 2 WINDOW 50
  LIMIT 0 10
  PARAMS 2 query_vector <binary_blob>
```

**Policy Options:**
- `POLICY ADHOC`: Force pre-filtering mode
- `POLICY BATCHES`: Force post-filtering mode
- (omit): Automatic selection via heuristic (recommended)

**BATCH_SIZE**: Optional batch size (BATCHES mode only)
- If omitted: Adaptive batch sizing based on selectivity
- If specified: Fixed batch size (disables dynamic switching)

---

## Configuration Parameters

### **Global Settings** (via `redis.conf` or `CONFIG SET`)

```redis
# Vector search timeout (milliseconds)
TIMEOUT 5000

# Default dialect for query parsing
DEFAULT_DIALECT 2
```

### **Per-Index Settings** (via `FT.CREATE`)

```redis
FT.CREATE idx ON HASH PREFIX 1 doc:
  SCHEMA
    embedding VECTOR HNSW 6
      TYPE FLOAT32
      DIM 128
      DISTANCE_METRIC L2
      M 16                    # Graph degree
      EF_CONSTRUCTION 200     # Build-time parameter
      EF_RUNTIME 10          # Search-time parameter
```

### **Runtime Parameters** (via query)

```redis
FT.SEARCH idx "(@tag:{value})=>[KNN 10 @vec $blob EF_RUNTIME 50]"
  PARAMS 2 blob <vector>
```

---

## Limitations and Considerations

### **Current Limitations:**

1. **Field expiration**: Filter predicates on expired fields checked during result iteration
2. **Multi-value vectors**: Not directly supported in hybrid queries (use separate queries)
3. **Range queries**: Use different mode selection (always ADHOC-like behavior)
4. **Cross-shard coordination**: In cluster mode, each shard runs hybrid search independently

### **Performance Considerations:**

1. **Filter complexity**: Complex boolean filters (many OR/AND clauses) increase overhead
2. **Index size**: Larger indices benefit more from BATCHES mode
3. **Vector dimension**: Higher dimensions increase distance computation cost
4. **Data type**: float16 and quantized types reduce memory and improve cache performance
5. **SIMD availability**: Performance varies significantly based on CPU capabilities

### **Best Practices:**

1. **Use default heuristic**: Let the ML model choose the mode (don't override unless benchmarking)
2. **Monitor query patterns**: Use `FT.PROFILE` to understand actual execution mode
3. **Index design**: Choose appropriate vector index type for your data size and query patterns
4. **Batch size tuning**: Only specify `BATCH_SIZE` if you've profiled and found optimal value
5. **Timeout setting**: Set appropriate timeouts for large indices to prevent runaway queries

---

## Debugging and Profiling

### **Check Last Search Mode**

```redis
FT.DEBUG VECSIM_INFO idx vector_field
```

Returns:
```
LAST_SEARCH_MODE: HYBRID_ADHOC_BF
```

Possible values:
- `STANDARD_KNN`: No filters (pure vector search)
- `HYBRID_ADHOC_BF`: Pre-filtering mode was used
- `HYBRID_BATCHES`: Post-filtering mode was used
- `HYBRID_BATCHES_TO_ADHOC_BF`: Started with BATCHES, switched to ADHOC

### **Profile Query Execution**

```redis
FT.PROFILE idx SEARCH QUERY "hybrid query..." PARAMS ...
```

Shows:
- Execution time breakdown
- Number of batches (if BATCHES mode)
- Filter selectivity
- Documents processed

---

## References

- **RediSearch Repository**: https://github.com/RediSearch/RediSearch
- **VectorSimilarity Library**: https://github.com/RedisAI/VectorSimilarity
- **Hybrid Search Implementation**: [`src/iterators/hybrid_reader.c`](../src/iterators/hybrid_reader.c)
- **Mode Selection Heuristics**: [`deps/VectorSimilarity/src/VecSim/algorithms/`](../deps/VectorSimilarity/src/VecSim/algorithms/)
- **Training Scripts**: [`deps/VectorSimilarity/scripts/`](../deps/VectorSimilarity/scripts/)
- **Documentation**: https://redis.io/docs/latest/develop/interact/search-and-query/query/vector-search/

---

## Version History

- **Redis 8.0**: RediSearch and VectorSimilarity integrated into Redis core
- **RediSearch 2.8**: Hybrid query support with FT.HYBRID command
- **RediSearch 2.6**: Initial hybrid search with automatic mode selection
- **RediSearch 2.4**: Vector similarity search with KNN queries

---

*Last Updated: February 2026*
