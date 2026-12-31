//! Zero-rehash corpus deduplication directly over Lance MinHash LSH scalar indexes.
//!
//! `lance-dedup-rs` consumes pre-built Lance MinHash LSH index files (`bands.lance` and
//! `signatures.lance`), clusters duplicates via star-graph edges and lock-free Union-Find
//! from [`corpus_dedup_fuzzy`], elects surviving representatives via
//! [`corpus_dedup_core::WinnerPolicy`], and emits non-destructive tagging columns back
//! onto the Lance dataset without rewriting text payloads.

pub mod config;
pub mod error;
pub mod index;

pub use config::{
    ClusterConfig, ColumnConflictPolicy, EmitPolarity, IndexConfig, LanceDedupConfig,
    OutputColumnConfig, PartialCoveragePolicy, WinnerConfig, DEFAULT_MAX_BUCKET_SIZE,
    DEFAULT_PARALLEL_MIN_DOCS, DEFAULT_SELECTED_COLUMN,
};
pub use corpus_dedup_core as core;
pub use corpus_dedup_fuzzy as fuzzy;
pub use error::{LanceDedupError, Result};
pub use index::{locate_minhash_index, LiveRowMask, LocatedMinHashIndex, MinHashSegment};
