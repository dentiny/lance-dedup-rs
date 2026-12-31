//! Fail-closed error types for Lance MinHash LSH deduplication.

use thiserror::Error;

/// Result alias using [`LanceDedupError`].
pub type Result<T> = std::result::Result<T, LanceDedupError>;

/// Errors produced by Lance MinHash LSH index validation, clustering, or column emission.
#[derive(Debug, Error)]
pub enum LanceDedupError {
    /// Invalid deduplication or output configuration parameter.
    #[error("invalid configuration: {message}")]
    InvalidConfig {
        /// Human-readable description of the configuration violation.
        message: String,
    },

    /// Target text column has no pre-built MinHash LSH scalar index (fail-closed).
    #[error(
        "missing MinHash LSH scalar index on column '{text_column}' in dataset '{dataset_uri}'"
    )]
    MissingMinHashIndex {
        /// Dataset URI that was inspected.
        dataset_uri: String,
        /// Target text column expected to carry a MinHash LSH index.
        text_column: String,
    },

    /// Segments belonging to the same MinHash LSH index disagree on parameters or format version.
    #[error("inconsistent MinHash LSH index segments on column '{text_column}': {detail}")]
    InconsistentSegments {
        /// Indexed text column name.
        text_column: String,
        /// Description of the parameter or schema mismatch across segments.
        detail: String,
    },

    /// One or more active fragments are not covered by the MinHash LSH index while
    /// [`crate::config::PartialCoveragePolicy::Fail`] is active.
    #[error(
        "MinHash LSH index on column '{text_column}' does not cover fragment ids {uncovered_fragment_ids:?}"
    )]
    UncoveredFragments {
        /// Indexed text column name.
        text_column: String,
        /// Sorted list of active fragment identifiers missing from the index bitmap.
        uncovered_fragment_ids: Vec<u32>,
    },

    /// Target output column already exists on the dataset while
    /// [`crate::config::ColumnConflictPolicy::Fail`] is active.
    #[error(
        "output column '{column}' already exists on dataset (set ColumnConflictPolicy::Overwrite to replace)"
    )]
    OutputColumnExists {
        /// Conflicting column name.
        column: String,
    },

    /// Required source, metadata, or linkage column does not exist in the dataset schema.
    #[error("missing required column '{column}' in dataset schema")]
    MissingColumn {
        /// Missing column name.
        column: String,
    },

    /// On-disk MinHash LSH index metadata or file schema violated expected format invariants.
    #[error("invalid MinHash LSH index format: {detail}")]
    InvalidIndexFormat {
        /// Description of the schema or metadata violation.
        detail: String,
    },

    /// Underlying filesystem or receipt I/O failure.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure (index metadata or selection-view receipt).
    #[error("json error: {0}")]
    SerdeJson(#[from] serde_json::Error),

    /// Underlying [`corpus_dedup_core::DedupError`] from clustering or policy validation.
    #[error("dedup error: {0}")]
    Dedup(#[from] corpus_dedup_core::DedupError),

    /// Underlying [`lance::Error`] from dataset, index, or storage operations.
    #[error("lance error: {0}")]
    Lance(#[from] lance::Error),
}

impl LanceDedupError {
    /// Creates a [`LanceDedupError::InvalidConfig`] with the given message.
    pub fn invalid_config(message: impl Into<String>) -> Self {
        Self::InvalidConfig {
            message: message.into(),
        }
    }

    /// Creates a [`LanceDedupError::InconsistentSegments`] for `text_column`.
    pub fn inconsistent_segments(
        text_column: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self::InconsistentSegments {
            text_column: text_column.into(),
            detail: detail.into(),
        }
    }

    /// Creates a [`LanceDedupError::InvalidIndexFormat`] with the given detail.
    pub fn invalid_index_format(detail: impl Into<String>) -> Self {
        Self::InvalidIndexFormat {
            detail: detail.into(),
        }
    }
}
