//! Index discovery configuration.

use serde::{Deserialize, Serialize};

use crate::config::validation::validate_column_name;
use crate::error::Result;

/// Configuration for locating and validating the pre-built MinHash LSH scalar index on a dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexConfig {
    /// Name of the text column carrying a pre-built MinHash LSH scalar index.
    pub text_column: String,
}

impl IndexConfig {
    /// Creates an index configuration targeting `text_column`.
    #[inline]
    pub fn new(text_column: impl Into<String>) -> Self {
        Self {
            text_column: text_column.into(),
        }
    }

    /// Validates index configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        validate_column_name("index.text_column", &self.text_column)
    }
}
