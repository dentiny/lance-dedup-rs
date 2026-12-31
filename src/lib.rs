//! Zero-rehash corpus deduplication directly over Lance MinHash LSH scalar indexes.
//!
//! `lance-dedup-rs` consumes pre-built Lance MinHash LSH index files (`bands.lance` and
//! `signatures.lance`), clusters duplicates via star-graph edges and lock-free Union-Find
//! from [`corpus_dedup_fuzzy`], elects surviving representatives via
//! [`corpus_dedup_core::WinnerPolicy`], and emits non-destructive tagging columns back
//! onto the Lance dataset without rewriting text payloads.

pub mod cluster;
pub mod config;
pub mod error;
pub mod index;
pub mod writer;

pub use cluster::{
    cluster_minhash_index, cluster_minhash_index_with_policy, project_candidate_metadata,
    resolve_cluster_u16, ClusterEngineStats, ClusterResolutionStats, ClusterResult, ProjectionSpec,
};
pub use config::{
    ClusterConfig, ColumnConflictPolicy, EmitPolarity, IndexConfig, LanceDedupConfig,
    OutputColumnConfig, WinnerConfig, DEFAULT_MAX_BUCKET_SIZE, DEFAULT_PARALLEL_MIN_DOCS,
    DEFAULT_SELECTED_COLUMN,
};
pub use corpus_dedup_core as core;
pub use corpus_dedup_fuzzy as fuzzy;
pub use error::{LanceDedupError, Result};
pub use index::{
    estimate_jaccard_u16, fetch_signatures, locate_minhash_index, BandPosting, BandsMergeReader,
    FetchedSignatures, LiveRowMask, LocatedMinHashIndex, MinHashSegment, DEFAULT_BAND_BATCH_ROWS,
};
pub use writer::{
    build_decision_batch_reader, emit_dedup_columns, write_selection_view, DecisionBatchReader,
    EmitResult, SelectionViewReceipt, SelectionViewResult, DEFAULT_EMIT_BATCH_ROWS,
};
