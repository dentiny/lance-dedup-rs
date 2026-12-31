//! Top-level deduplication pipeline configuration composed of stage-focused sub-configs.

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
    /// Stage 1: target indexed text column and fragment coverage policy.
    pub index: IndexConfig,
    /// Stage 2 & 3: hot-bucket protection, non-transitive rescue, and DSU parallelism.
    pub cluster: ClusterConfig,
    /// Stage 3: winner-election policy and lazy metadata projection columns.
    pub winner: WinnerConfig,
    /// Stage 4: non-destructive output column schema, polarity, branch isolation, and selection
    /// view options.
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

    /// Replaces the Stage 1 index discovery and coverage configuration.
    #[inline]
    pub fn with_index(mut self, index: IndexConfig) -> Self {
        self.index = index;
        self
    }

    /// Replaces the Stage 2 & 3 clustering and non-transitive rescue configuration.
    #[inline]
    pub fn with_cluster(mut self, cluster: ClusterConfig) -> Self {
        self.cluster = cluster;
        self
    }

    /// Replaces the Stage 3 winner-election and metadata projection configuration.
    #[inline]
    pub fn with_winner(mut self, winner: WinnerConfig) -> Self {
        self.winner = winner;
        self
    }

    /// Replaces the Stage 4 output column emission configuration.
    #[inline]
    pub fn with_output(mut self, output: OutputColumnConfig) -> Self {
        self.output = output;
        self
    }

    /// Validates every sub-configuration and cross-stage column invariants (fail-closed).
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

#[cfg(test)]
mod tests {
    use corpus_dedup_core::BuiltInPolicy;
    use corpus_dedup_fuzzy::HotBucketPolicy;

    use crate::config::{
        ClusterConfig, ColumnConflictPolicy, IndexConfig, OutputColumnConfig,
        PartialCoveragePolicy, WinnerConfig, DEFAULT_MAX_BUCKET_SIZE,
    };

    use super::LanceDedupConfig;

    #[test]
    fn default_and_composed_config_validate_and_roundtrip_json() {
        let base = LanceDedupConfig::new("text");
        assert_eq!(base.index.text_column, "text");
        assert_eq!(base.index.coverage_policy, PartialCoveragePolicy::Fail);
        assert_eq!(base.cluster.max_bucket_size, Some(DEFAULT_MAX_BUCKET_SIZE));
        assert_eq!(base.cluster.hot_bucket_policy, HotBucketPolicy::Truncate);
        assert_eq!(base.winner.policy, BuiltInPolicy::LowestId);
        base.validate().expect("default config valid");

        let full = LanceDedupConfig::new("text")
            .with_index(
                IndexConfig::new("text").with_coverage_policy(PartialCoveragePolicy::KeepUncovered),
            )
            .with_cluster(
                ClusterConfig::new()
                    .with_max_bucket_size(Some(2_048))
                    .with_hot_bucket_policy(HotBucketPolicy::Skip)
                    .with_non_transitive_rescue(0.75)
                    .with_parallel_threshold(512),
            )
            .with_winner(
                WinnerConfig::highest_quality("quality_score").with_text_len_column("text_len"),
            )
            .with_output(
                OutputColumnConfig::selected("selected")
                    .with_cluster_id_column("cluster_id")
                    .with_duplicate_of_column("duplicate_of")
                    .with_conflict_policy(ColumnConflictPolicy::Overwrite)
                    .with_branch("dedup-staging")
                    .with_bitmap_index(true),
            );

        full.validate().expect("full composed config valid");

        let json = serde_json::to_string(&full).expect("serialize LanceDedupConfig");
        let decoded: LanceDedupConfig =
            serde_json::from_str(&json).expect("deserialize LanceDedupConfig");
        assert_eq!(decoded, full);
    }

    #[test]
    fn composed_config_propagates_subconfig_errors_and_rejects_cross_stage_collisions() {
        // Sub-config error propagation.
        assert!(LanceDedupConfig::new("").validate().is_err());
        assert!(LanceDedupConfig::new("text")
            .with_cluster(ClusterConfig::new().with_max_bucket_size(Some(0)))
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("text")
            .with_winner(WinnerConfig::default().with_policy(BuiltInPolicy::HighestQuality))
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("text")
            .with_output(OutputColumnConfig::selected(""))
            .validate()
            .is_err());

        // Cross-stage input/output column collisions.
        assert!(LanceDedupConfig::new("text")
            .with_output(OutputColumnConfig::selected("text"))
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("text")
            .with_winner(WinnerConfig::highest_quality("score"))
            .with_output(OutputColumnConfig::selected("selected").with_cluster_id_column("score"))
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("text")
            .with_winner(WinnerConfig::longest_doc().with_text_len_column("doc_bytes"))
            .with_output(
                OutputColumnConfig::selected("selected").with_hygiene_pass_column("doc_bytes"),
            )
            .validate()
            .is_err());
    }
}
