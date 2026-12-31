//! End-to-end deduplication pipeline configuration for Lance MinHash LSH indexes.

use corpus_dedup_core::BuiltInPolicy;
use corpus_dedup_fuzzy::HotBucketPolicy;
use serde::{Deserialize, Serialize};

use crate::config::output::{validate_column_name, OutputColumnConfig};
use crate::error::{LanceDedupError, Result};

/// Default safety cap on active documents per LSH bucket before hot-bucket handling triggers.
pub const DEFAULT_MAX_BUCKET_SIZE: usize = corpus_dedup_fuzzy::lsh::config::DEFAULT_MAX_BUCKET_SIZE;

/// Default minimum document count before switching from serial to parallel Rayon execution.
pub const DEFAULT_PARALLEL_THRESHOLD: usize = 1_024;

/// Policy governing active dataset fragments that are not covered by the MinHash LSH index.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartialCoveragePolicy {
    /// Fail closed with [`LanceDedupError::UncoveredFragments`] if any active fragment is missing
    /// from the MinHash LSH index.
    #[default]
    Fail,
    /// Deduplicate indexed fragments and conservatively keep uncovered rows as surviving
    /// singletons (`is_selected = true`).
    KeepUncovered,
}

/// Configuration for zero-rehash corpus deduplication directly over a Lance dataset's pre-built
/// MinHash LSH scalar index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanceDedupConfig {
    /// Lance dataset URI (local path, `s3://`, `oci://`, etc.).
    pub dataset_uri: String,
    /// Name of the text column carrying a pre-built MinHash LSH scalar index.
    pub text_column: String,
    /// Built-in winner-election policy governing representative survival within each cluster.
    pub policy: BuiltInPolicy,
    /// Quality score column projected lazily for [`BuiltInPolicy::HighestQuality`].
    pub quality_column: Option<String>,
    /// Optional precomputed document-length column projected lazily for
    /// [`BuiltInPolicy::LongestDoc`].
    ///
    /// When `None` under [`BuiltInPolicy::LongestDoc`], byte lengths are computed on demand from
    /// [`Self::text_column`] only for multi-document candidate clusters.
    pub text_len_column: Option<String>,
    /// Optional upper bound on active documents per LSH bucket before [`Self::hot_bucket_policy`]
    /// triggers.
    pub max_bucket_size: Option<usize>,
    /// Handling strategy when an LSH bucket exceeds [`Self::max_bucket_size`].
    pub hot_bucket_policy: HotBucketPolicy,
    /// Optional minimum `u16`-signature estimated Jaccard threshold for non-transitive rescue.
    ///
    /// When `Some(threshold)`, members of multi-document clusters whose estimated Jaccard against
    /// elected cluster representatives falls below `threshold` are rescued back to surviving
    /// representatives, preventing false `A ≈ B, B ≈ C` transitive chains.
    pub non_transitive_rescue_threshold: Option<f64>,
    /// Policy governing dataset fragments not covered by the MinHash LSH index.
    pub coverage_policy: PartialCoveragePolicy,
    /// Minimum document count before using parallel DSU and cluster processing.
    pub parallel_threshold: usize,
    /// Output column schema, polarity, conflict policy, branch isolation, and selection view
    /// options.
    pub output: OutputColumnConfig,
}

impl LanceDedupConfig {
    /// Creates a fail-closed default configuration targeting `text_column` in `dataset_uri`.
    #[inline]
    pub fn new(dataset_uri: impl Into<String>, text_column: impl Into<String>) -> Self {
        Self {
            dataset_uri: dataset_uri.into(),
            text_column: text_column.into(),
            policy: BuiltInPolicy::LowestId,
            quality_column: None,
            text_len_column: None,
            max_bucket_size: Some(DEFAULT_MAX_BUCKET_SIZE),
            hot_bucket_policy: HotBucketPolicy::Truncate,
            non_transitive_rescue_threshold: None,
            coverage_policy: PartialCoveragePolicy::Fail,
            parallel_threshold: DEFAULT_PARALLEL_THRESHOLD,
            output: OutputColumnConfig::default(),
        }
    }

    /// Sets the built-in winner-election policy.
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

    /// Sets an upper bound on documents per LSH bucket (`None` disables capping).
    #[inline]
    pub fn with_max_bucket_size(mut self, max_bucket_size: Option<usize>) -> Self {
        self.max_bucket_size = max_bucket_size;
        self
    }

    /// Sets the hot-bucket policy applied when a bucket exceeds [`Self::max_bucket_size`].
    #[inline]
    pub fn with_hot_bucket_policy(mut self, policy: HotBucketPolicy) -> Self {
        self.hot_bucket_policy = policy;
        self
    }

    /// Enables `u16`-signature non-transitive rescue with minimum estimated Jaccard `min_jaccard`.
    #[inline]
    pub fn with_non_transitive_rescue(mut self, min_jaccard: f64) -> Self {
        self.non_transitive_rescue_threshold = Some(min_jaccard);
        self
    }

    /// Sets the policy applied when some active fragments are uncovered by the MinHash LSH index.
    #[inline]
    pub fn with_coverage_policy(mut self, policy: PartialCoveragePolicy) -> Self {
        self.coverage_policy = policy;
        self
    }

    /// Sets the minimum document count for parallel execution.
    #[inline]
    pub fn with_parallel_threshold(mut self, parallel_threshold: usize) -> Self {
        self.parallel_threshold = parallel_threshold;
        self
    }

    /// Replaces the output column configuration.
    #[inline]
    pub fn with_output(mut self, output: OutputColumnConfig) -> Self {
        self.output = output;
        self
    }

    /// Validates all pipeline and output configuration invariants (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if self.dataset_uri.trim().is_empty() {
            return Err(LanceDedupError::invalid_config(
                "dataset_uri must not be empty",
            ));
        }

        validate_column_name("text_column", &self.text_column)?;

        if let Some(ref col) = self.quality_column {
            validate_column_name("quality_column", col)?;
        }
        if self.policy == BuiltInPolicy::HighestQuality && self.quality_column.is_none() {
            return Err(LanceDedupError::invalid_config(
                "quality_column must be set when policy is highest_quality",
            ));
        }

        if let Some(ref col) = self.text_len_column {
            validate_column_name("text_len_column", col)?;
        }

        if matches!(self.max_bucket_size, Some(0)) {
            return Err(LanceDedupError::invalid_config(
                "max_bucket_size must be > 0 when set",
            ));
        }

        if let Some(threshold) = self.non_transitive_rescue_threshold {
            if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                return Err(LanceDedupError::invalid_config(format!(
                    "non_transitive_rescue_threshold must be finite and in [0, 1], got {threshold}"
                )));
            }
        }

        self.output.validate()?;

        let input_columns: Vec<&str> = std::iter::once(self.text_column.as_str())
            .chain(self.quality_column.as_deref())
            .chain(self.text_len_column.as_deref())
            .collect();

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
    use more_asserts::assert_gt;

    use crate::config::{
        ColumnConflictPolicy, OutputColumnConfig, PartialCoveragePolicy, DEFAULT_MAX_BUCKET_SIZE,
        DEFAULT_PARALLEL_THRESHOLD,
    };

    use super::LanceDedupConfig;

    #[test]
    fn default_config_and_full_builder_validate_and_roundtrip_json() {
        assert_gt!(DEFAULT_MAX_BUCKET_SIZE, 0);
        assert_gt!(DEFAULT_PARALLEL_THRESHOLD, 0);

        let base = LanceDedupConfig::new("/tmp/corpus.lance", "text");
        assert_eq!(base.policy, BuiltInPolicy::LowestId);
        assert_eq!(base.coverage_policy, PartialCoveragePolicy::Fail);
        assert_eq!(base.hot_bucket_policy, HotBucketPolicy::Truncate);
        assert_eq!(base.max_bucket_size, Some(DEFAULT_MAX_BUCKET_SIZE));
        base.validate().expect("default config valid");

        let full = LanceDedupConfig::new("s3://bucket/corpus.lance", "text")
            .with_policy(BuiltInPolicy::HighestQuality)
            .with_quality_column("quality_score")
            .with_text_len_column("text_len")
            .with_max_bucket_size(Some(2_048))
            .with_hot_bucket_policy(HotBucketPolicy::Skip)
            .with_non_transitive_rescue(0.75)
            .with_coverage_policy(PartialCoveragePolicy::KeepUncovered)
            .with_parallel_threshold(512)
            .with_output(
                OutputColumnConfig::selected("selected")
                    .with_cluster_id_column("cluster_id")
                    .with_duplicate_of_column("duplicate_of")
                    .with_conflict_policy(ColumnConflictPolicy::Overwrite)
                    .with_branch("dedup-staging")
                    .with_bitmap_index(true),
            );

        full.validate().expect("full config valid");

        let json = serde_json::to_string(&full).expect("serialize LanceDedupConfig");
        let decoded: LanceDedupConfig =
            serde_json::from_str(&json).expect("deserialize LanceDedupConfig");
        assert_eq!(decoded, full);
    }

    #[test]
    fn config_validation_rejects_invalid_inputs_and_thresholds() {
        assert!(LanceDedupConfig::new("", "text").validate().is_err());
        assert!(LanceDedupConfig::new("   ", "text").validate().is_err());
        assert!(LanceDedupConfig::new("/tmp/ds", "").validate().is_err());
        assert!(LanceDedupConfig::new("/tmp/ds", "_rowaddr")
            .validate()
            .is_err());

        // HighestQuality requires a quality column.
        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_policy(BuiltInPolicy::HighestQuality)
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_policy(BuiltInPolicy::HighestQuality)
            .with_quality_column("   ")
            .validate()
            .is_err());
        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_policy(BuiltInPolicy::LongestDoc)
            .with_text_len_column("")
            .validate()
            .is_err());

        // Hot-bucket cap must be > 0 when set, while None disables capping.
        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_max_bucket_size(Some(0))
            .validate()
            .is_err());
        LanceDedupConfig::new("/tmp/ds", "text")
            .with_max_bucket_size(None)
            .validate()
            .expect("uncapped bucket size valid");

        // Non-transitive rescue threshold must be finite and within [0.0, 1.0].
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(LanceDedupConfig::new("/tmp/ds", "text")
                .with_non_transitive_rescue(bad)
                .validate()
                .is_err());
        }
        for ok in [0.0, 0.5, 1.0] {
            LanceDedupConfig::new("/tmp/ds", "text")
                .with_non_transitive_rescue(ok)
                .validate()
                .expect("boundary rescue threshold valid");
        }
    }

    #[test]
    fn config_validation_rejects_output_collision_with_input_columns() {
        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_output(OutputColumnConfig::selected("text"))
            .validate()
            .is_err());

        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_policy(BuiltInPolicy::HighestQuality)
            .with_quality_column("score")
            .with_output(OutputColumnConfig::selected("selected").with_cluster_id_column("score"))
            .validate()
            .is_err());

        assert!(LanceDedupConfig::new("/tmp/ds", "text")
            .with_text_len_column("doc_bytes")
            .with_output(
                OutputColumnConfig::selected("selected").with_hygiene_pass_column("doc_bytes"),
            )
            .validate()
            .is_err());
    }
}
