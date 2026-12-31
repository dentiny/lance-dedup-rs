//! Index discovery and fragment coverage configuration.

use serde::{Deserialize, Serialize};

use crate::config::validation::validate_column_name;
use crate::error::Result;

/// Policy governing active dataset fragments that are not covered by the MinHash LSH index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialCoveragePolicy {
    /// Fail closed with [`crate::error::LanceDedupError::UncoveredFragments`] if any active
    /// fragment is missing from the MinHash LSH index.
    #[default]
    Fail,
    /// Deduplicate indexed fragments and conservatively keep uncovered rows as surviving
    /// singletons (`is_selected = true`).
    KeepUncovered,
}

/// Configuration for locating and validating the pre-built MinHash LSH scalar index on a dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexConfig {
    /// Name of the text column carrying a pre-built MinHash LSH scalar index.
    pub text_column: String,
    /// Policy governing active dataset fragments not covered by the MinHash LSH index.
    pub coverage_policy: PartialCoveragePolicy,
}

impl IndexConfig {
    /// Creates a fail-closed index configuration targeting `text_column`.
    #[inline]
    pub fn new(text_column: impl Into<String>) -> Self {
        Self {
            text_column: text_column.into(),
            coverage_policy: PartialCoveragePolicy::Fail,
        }
    }

    /// Sets the policy applied when some active fragments are uncovered by the MinHash LSH index.
    #[inline]
    pub fn with_coverage_policy(mut self, policy: PartialCoveragePolicy) -> Self {
        self.coverage_policy = policy;
        self
    }

    /// Validates index configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        validate_column_name("index.text_column", &self.text_column)
    }
}
