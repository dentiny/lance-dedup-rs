//! Top-level deduplication pipeline configuration composed of focused sub-configs.

use serde::{Deserialize, Serialize};

use crate::config::cluster::ClusterConfig;
use crate::config::index::IndexConfig;
use crate::config::output::OutputColumnConfig;
use crate::config::winner::WinnerConfig;
use crate::error::{LanceDedupError, Result};

/// End-to-end configuration for zero-rehash corpus deduplication directly over a Lance dataset's
/// pre-built MinHash LSH scalar index.
///
/// Decoupled from any specific dataset handle or URI so the same validated configuration can be
/// reused across datasets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanceDedupConfig {
    /// Target indexed text column and fragment coverage policy.
    pub index: IndexConfig,
    /// Hot-bucket protection, non-transitive rescue, and DSU parallelism options.
    pub cluster: ClusterConfig,
    /// Winner-election policy and lazy metadata projection columns.
    pub winner: WinnerConfig,
    /// Non-destructive output column schema, polarity, conflict policy, and branch isolation
    /// options.
    pub output: OutputColumnConfig,
}

impl LanceDedupConfig {
    /// Creates a fail-closed default configuration targeting `text_column`.
    #[inline]
    pub fn new(text_column: impl Into<String>) -> Self {
        Self {
            index: IndexConfig::new(text_column),
            cluster: ClusterConfig::default(),
            winner: WinnerConfig::default(),
            output: OutputColumnConfig::default(),
        }
    }

    /// Replaces the index discovery and fragment coverage configuration.
    #[inline]
    pub fn with_index(mut self, index: IndexConfig) -> Self {
        self.index = index;
        self
    }

    /// Replaces the clustering and non-transitive rescue configuration.
    #[inline]
    pub fn with_cluster(mut self, cluster: ClusterConfig) -> Self {
        self.cluster = cluster;
        self
    }

    /// Replaces the winner-election and metadata projection configuration.
    #[inline]
    pub fn with_winner(mut self, winner: WinnerConfig) -> Self {
        self.winner = winner;
        self
    }

    /// Replaces the output column emission configuration.
    #[inline]
    pub fn with_output(mut self, output: OutputColumnConfig) -> Self {
        self.output = output;
        self
    }

    /// Validates every sub-configuration and cross-config column invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        self.index.validate()?;
        self.cluster.validate()?;
        self.winner.validate()?;
        self.output.validate()?;

        let mut input_columns = Vec::with_capacity(3);
        input_columns.push(self.index.text_column.as_str());
        input_columns.extend(self.winner.projected_columns());

        for target in self.output.all_target_columns() {
            if input_columns.contains(&target) {
                return Err(LanceDedupError::invalid_config(format!(
                    "output target column '{target}' collides with an input column"
                )));
            }
        }

        Ok(())
    }
}
