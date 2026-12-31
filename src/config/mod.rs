//! Configuration contracts for Lance MinHash LSH deduplication and Arrow output batches.

pub mod cluster;
pub mod dedup;
pub mod index;
pub mod output;
mod validation;
pub mod winner;

pub use cluster::{ClusterConfig, DEFAULT_MAX_BUCKET_SIZE, DEFAULT_PARALLEL_MIN_DOCS};
pub use dedup::LanceDedupConfig;
pub use index::IndexConfig;
pub use output::{
    EmitPolarity, OutputColumnConfig, DEFAULT_OUTPUT_BATCH_ROWS, DEFAULT_SELECTED_COLUMN,
};
pub use winner::WinnerConfig;
