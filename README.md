# `lance-dedup-rs`

Zero-rehash corpus deduplication directly over pre-built [Lance](https://lancedb.github.io/lance/) MinHash LSH scalar indexes.

`lance-dedup-rs` is a **pure read-only computation engine**: it consumes pre-built Lance MinHash LSH index files (`bands.lance` and `signatures.lance`), clusters near-duplicates via star-graph edges and Union-Find from [`corpus-dedup-fuzzy`](https://crates.io/crates/corpus-dedup-fuzzy), elects surviving representatives via [`corpus-dedup-core::WinnerPolicy`](https://crates.io/crates/corpus-dedup-core), and streams `_rowaddr`-aligned Arrow `RecordBatch`es without reading full text payloads or mutating the input dataset.

---

## Why `lance-dedup-rs`?

Lance's built-in MinHash LSH scalar index supports online single-query nearest-neighbor search (`MinHashQuery`), not corpus-wide batch deduplication:

- **Zero text re-reading & zero rehashing**: skips scanning multi-hundred-GB text columns, re-tokenizing, re-shingling, re-hashing, and external sorting.
- **Pure read-only Arrow stream output**: returns a `_rowaddr`-aligned Arrow `RecordBatchReader` (`DecisionBatchReader`) with user-named columns and configurable polarity (`Selected` or `IsDuplicate`). Callers stay in complete control of persistence — merge directly into `main`, isolate onto a Lance branch, build a `BITMAP` index, write Parquet, or pipe straight into DataFusion.
- **Fail-closed safety**: rejects missing MinHash indexes, inconsistent multi-segment parameters, uncovered fragments, and corrupt index schemas rather than silently falling back or producing partial results.

---

## How Lance MinHash LSH Scalar Index Works

Understanding the on-disk layout of Lance's MinHash LSH scalar index explains how `lance-dedup-rs` deduplicates an entire corpus without touching the `text` column.

### 1. Per-Segment On-Disk Layout

A logical MinHash LSH index in a Lance dataset manifest is backed by one or more physical **segments** (for example, created in parallel across disjoint fragment groups or accumulated across incremental index builds). Each physical segment lives under `_indices/{uuid}/` and stores two fixed-width Lance files:

1. **`signatures.lance`** — one row per indexed document, where the row number is the segment-local `local_doc_id: u32`:
   - `_rowaddr: UInt64` — physical Lance row address `(fragment_id << 32) | row_offset` (from format version `1` onward).
   - `signature: FixedSizeList<UInt16, num_hashes>` — stored `fullzip` with `compression = none`. Each 64-bit MinHash minimum is compressed to 16 bits via 2-universal multiply-shift hashing (*b*-bit MinHash), giving fixed byte offsets `local_doc_id * (8 + 2 * k)` for O(1) random range reads.
2. **`bands.lance`** — one row per `(band_key, doc_id)` posting, **globally sorted ascending by `(band_key, doc_id)`** within the segment:
   - `band_key: UInt64` — packs `band_id` in the high 8 bits and a 56-bit hash of the `num_hashes / num_bands` signature values in that band in the low 56 bits.
   - `doc_id: UInt32` — row number into that segment's `signatures.lance`.

Both files repeat the serialized `MinHashLshIndexDetails` (`num_hashes`, `num_bands`, `shingle_size`, `tokenizer`, `signature_version`) and format version in their schema metadata.

### 2. Two Important Lance Index Edge Cases

- **Logical deletions (Deletion Vectors)**: Lance deletes rows lazily by writing a per-fragment Deletion Vector. Deleted rows can remain physically present inside `signatures.lance` and `bands.lance` until compaction/remapping. If not masked out, a deleted high-quality document could win `WinnerPolicy` and suppress live duplicates!
- **Tokenless rows**: Documents whose text produces zero tokens (such as empty strings) are intentionally omitted from `signatures.lance` and `bands.lance`. When emitting 1:1 aligned output rows for the dataset, these live rows are preserved as unique singletons (`selected = true`).

---

## How `lance-dedup-rs` Deduplicates Over the Index

1. **Index Discovery & Fail-Closed Validation (`locate_minhash_index`)**
   - Locates the MinHash LSH scalar index on `text_column` and verifies that every physical segment shares identical `(num_hashes, num_bands, shingle_size, tokenizer, signature_version)` and that all active fragments are covered.
   - Projects **only `_rowaddr`** sequentially from each segment's `signatures.lance` (zero signature I/O, zero text I/O) to construct a dense global index `global_doc_idx: u32 <-> (segment_idx, local_doc_id, _rowaddr)`.
   - **Zero-cost live mask fast path (`LiveRowMask`)**: inspects fragment manifest metadata first. When no indexed fragment has a deletion file and all referenced fragments are active, all Deletion Vector I/O and bitset allocation are skipped completely (`LiveRowMask::all_live`, 0 bytes allocated, O(1) bounds check). Only when deletions actually exist does `LiveRowMask` allocate a compact 1-bit/doc bitset.

2. **Single-Segment Streaming & Multi-Segment `S`-Way Min-Heap Merge (`BandsMergeReader`)**
   - **Single segment (`S = 1`)**: streams `bands.lance` sequentially in zero-copy Arrow batches (~262K rows / ~3 MiB per batch) with no heap overhead.
   - **Multiple segments (`S > 1`)**: since each segment's `bands.lance` is already sorted ascending by `(band_key, doc_id)` and uses identical band hashing, `BandsMergeReader` runs an **`S`-way streaming min-heap merge** (`BinaryHeap<Reverse<(BandPosting, usize)>>`). Memory stays strictly bounded to 1 decoded batch per segment plus `O(S)` heap entries — zero external sort and zero global buffering — while merging cross-segment duplicate candidates sharing the same `band_key`.
   - Deleted documents are filtered out on the fly (skipped completely on the zero-deletion fast path).

3. **Star-Graph Emission, Union-Find, Lazy Projection & `u16` Non-Transitive Rescue**
   - Each contiguous `band_key` bucket applies `HotBucketPolicy::{Truncate, Skip}` against `max_bucket_size`, then emits `k - 1` star-graph edges `(hub, member)` into `SerialDsu` or lock-free `ParallelDsu` (switched at `parallel_min_docs`).
   - Only members of **multi-document connected components (`comp_size >= 2`)** incur downstream metadata or signature I/O; singletons pass through untouched:
     - `WinnerConfig::lowest_id()` → **0 main-table reads** (uses `_rowaddr` directly).
     - `WinnerConfig::highest_quality("quality")` → projects only `"quality"` via `FileFragment::take` for candidate offsets.
     - `WinnerConfig::longest_doc()` → projects only `text_len_column` (or lazily measures UTF-8 length of `text_column` only for candidate rows).
   - When `non_transitive_rescue_threshold` is enabled, `fetch_signatures` reads `u16` signatures on demand for candidate docs using sorted, gap-coalesced ranged reads (bridging gaps ≤ 64 rows, bounded to 4 concurrent reads), then re-verifies candidates against accepted representatives in descending `WinnerPolicy` order to break false `A ≈ B, B ≈ C` transitive chains.

4. **Read-Only Arrow `RecordBatchReader` Output (`DecisionBatchReader`)**
   - Streams `_rowaddr`-aligned Arrow `RecordBatch`es for every live dataset row without touching text payloads:
     - `_rowaddr: UInt64` (`NOT NULL`)
     - `<column_name>: Boolean` (`NOT NULL`, polarity `Selected` or `IsDuplicate`)
     - optional `<cluster_id_column>: UInt64` (`NOT NULL`)
     - optional `<duplicate_of_column>: UInt64` (`NULLABLE`)

---

## Quick Start

```rust
use lance::Dataset;
use lance::index::DatasetIndexExt;
use lance_core::ROW_ADDR;
use lance_index::IndexType;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_dedup_rs::{
    ClusterConfig, LanceDedupConfig, LanceTextDeduplicator, OutputColumnConfig, WinnerConfig,
};

# async fn run(mut dataset: Dataset) -> Result<(), Box<dyn std::error::Error>> {
let config = LanceDedupConfig::new("text")
    .with_cluster(ClusterConfig::new().with_non_transitive_rescue(0.75))
    .with_winner(WinnerConfig::highest_quality("quality"))
    .with_output(
        OutputColumnConfig::selected("selected")
            .with_cluster_id_column("dedup_cluster_id")
            .with_duplicate_of_column("duplicate_of"),
    );

// 1. Pure read-only zero-rehash deduplication (reusable across datasets).
let dedup = LanceTextDeduplicator::try_new(config)?;
let output = dedup.run(&dataset).await?;

// 2. Caller controls persistence: e.g. isolate on a Lance branch + non-destructive merge.
let mut branch = dataset
    .create_branch("dedup-staging", dataset.version().version, None)
    .await?;
branch.merge(output.batches, ROW_ADDR, ROW_ADDR).await?;

// 3. Optionally build a BITMAP scalar index on the emitted boolean column.
let bitmap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
branch
    .create_index(&["selected"], IndexType::Bitmap, None, &bitmap_params, true)
    .await?;
# Ok(())
# }
```

---

## Examples

Run the included end-to-end examples locally:

```bash
# Branch isolation + non-destructive `_rowaddr` merge + BITMAP scalar index + SQL query
cargo run --release --example branch_and_bitmap_index

# Latency comparison: full text scan & MinHash rehash vs. zero-rehash over Lance MinHash index
cargo run --release --example bench_lance_dedup
```

---

## License

MIT
