//! Zero-rehash corpus deduplication directly over Lance MinHash LSH scalar indexes.
//!
//! `lance-dedup-rs` is a pure read-only computation engine: it consumes pre-built Lance MinHash
//! LSH index files (`bands.lance` and `signatures.lance`), clusters duplicates via star-graph
//! edges and lock-free Union-Find from [`corpus_dedup_fuzzy`], elects surviving representatives
//! via [`corpus_dedup_core::WinnerPolicy`], and emits `_rowaddr`-aligned Arrow `RecordBatch`
//! streams without mutating the source dataset.

pub mod cluster;
pub mod config;
pub mod error;
pub mod index;
pub mod output;
pub mod runner;

pub use cluster::{
    cluster_minhash_index, cluster_minhash_index_with_policy, project_candidate_metadata,
    resolve_cluster_u16, ClusterEngineStats, ClusterResolutionStats, ClusterResult, ProjectionSpec,
};
pub use config::{
    ClusterConfig, EmitPolarity, IndexConfig, LanceDedupConfig, OutputColumnConfig, WinnerConfig,
    DEFAULT_MAX_BUCKET_SIZE, DEFAULT_OUTPUT_BATCH_ROWS, DEFAULT_PARALLEL_MIN_DOCS,
    DEFAULT_SELECTED_COLUMN,
};
pub use corpus_dedup_core as core;
pub use corpus_dedup_fuzzy as fuzzy;
pub use error::{LanceDedupError, Result};
pub use index::{
    estimate_jaccard_u16, fetch_signatures, locate_minhash_index, BandPosting, BandsMergeReader,
    FetchedSignatures, LiveRowMask, LocatedMinHashIndex, MinHashSegment, DEFAULT_BAND_BATCH_ROWS,
};
pub use output::{build_decision_batch_reader, DecisionBatchReader};
pub use runner::{LanceDedupOutput, LanceDedupStats, LanceTextDeduplicator, MinHashIndexSummary};
