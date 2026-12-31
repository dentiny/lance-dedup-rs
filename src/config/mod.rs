//! Configuration contracts for Lance MinHash LSH deduplication and output column emission.

pub mod cluster;
pub mod dedup;
pub mod index;
pub mod output;
mod validation;
pub mod winner;

pub use cluster::{ClusterConfig, DEFAULT_MAX_BUCKET_SIZE, DEFAULT_PARALLEL_THRESHOLD};
pub use dedup::LanceDedupConfig;
pub use index::{IndexConfig, PartialCoveragePolicy};
pub use output::{ColumnConflictPolicy, EmitPolarity, OutputColumnConfig, DEFAULT_SELECTED_COLUMN};
pub use winner::WinnerConfig;
