//! Configuration contracts for Lance MinHash LSH deduplication and output column emission.

pub mod dedup;
pub mod output;

pub use dedup::{
    LanceDedupConfig, PartialCoveragePolicy, DEFAULT_MAX_BUCKET_SIZE, DEFAULT_PARALLEL_THRESHOLD,
};
pub use output::{ColumnConflictPolicy, EmitPolarity, OutputColumnConfig, DEFAULT_SELECTED_COLUMN};
