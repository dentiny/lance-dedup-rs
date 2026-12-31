//! Winner-election policy and lazy metadata projection configuration.

use corpus_dedup_core::BuiltInPolicy;
use serde::{Deserialize, Serialize};

use crate::config::validation::validate_column_name;
use crate::error::{LanceDedupError, Result};

/// Configuration governing cluster representative election and lazy metadata column projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WinnerConfig {
    /// Built-in winner-election policy governing representative survival within each cluster.
    pub policy: BuiltInPolicy,
    /// Quality score column projected lazily for [`BuiltInPolicy::HighestQuality`].
    pub quality_column: Option<String>,
    /// Optional precomputed document-length column projected lazily for
    /// [`BuiltInPolicy::LongestDoc`].
    ///
    /// When `None` under [`BuiltInPolicy::LongestDoc`], byte lengths are computed on demand from
    /// the indexed text column only for multi-document candidate clusters.
    pub text_len_column: Option<String>,
}

impl Default for WinnerConfig {
    fn default() -> Self {
        Self::lowest_id()
    }
}

impl WinnerConfig {
    /// Selects the lowest-ID document in each cluster (zero main-table metadata reads).
    #[inline]
    pub fn lowest_id() -> Self {
        Self {
            policy: BuiltInPolicy::LowestId,
            quality_column: None,
            text_len_column: None,
        }
    }

    /// Selects the highest-quality document in each cluster using `quality_column`.
    #[inline]
    pub fn highest_quality(quality_column: impl Into<String>) -> Self {
        Self {
            policy: BuiltInPolicy::HighestQuality,
            quality_column: Some(quality_column.into()),
            text_len_column: None,
        }
    }

    /// Selects the longest document in each cluster (optionally using a precomputed length column).
    #[inline]
    pub fn longest_doc() -> Self {
        Self {
            policy: BuiltInPolicy::LongestDoc,
            quality_column: None,
            text_len_column: None,
        }
    }

    /// Replaces the built-in winner-election policy.
    #[inline]
    pub fn with_policy(mut self, policy: BuiltInPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Sets the quality score column used by [`BuiltInPolicy::HighestQuality`].
    #[inline]
    pub fn with_quality_column(mut self, column: impl Into<String>) -> Self {
        self.quality_column = Some(column.into());
        self
    }

    /// Sets an optional precomputed text-length column used by [`BuiltInPolicy::LongestDoc`].
    #[inline]
    pub fn with_text_len_column(mut self, column: impl Into<String>) -> Self {
        self.text_len_column = Some(column.into());
        self
    }

    /// Returns all configured metadata columns that may be projected from the dataset.
    pub fn projected_columns(&self) -> Vec<&str> {
        let mut cols = Vec::with_capacity(2);
        if let Some(ref col) = self.quality_column {
            cols.push(col.as_str());
        }
        if let Some(ref col) = self.text_len_column {
            cols.push(col.as_str());
        }
        cols
    }

    /// Validates winner-election policy and metadata column invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if let Some(ref col) = self.quality_column {
            validate_column_name("winner.quality_column", col)?;
        }
        if self.policy == BuiltInPolicy::HighestQuality && self.quality_column.is_none() {
            return Err(LanceDedupError::invalid_config(
                "winner.quality_column must be set when winner.policy is highest_quality",
            ));
        }

        if let Some(ref col) = self.text_len_column {
            validate_column_name("winner.text_len_column", col)?;
        }

        Ok(())
    }
}
