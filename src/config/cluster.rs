//! Clustering, hot-bucket protection, non-transitive rescue, and parallelism configuration.

use corpus_dedup_fuzzy::HotBucketPolicy;
use serde::{Deserialize, Serialize};

use crate::error::{LanceDedupError, Result};

/// Default safety cap on active documents per LSH bucket before hot-bucket handling triggers.
pub const DEFAULT_MAX_BUCKET_SIZE: usize = corpus_dedup_fuzzy::lsh::config::DEFAULT_MAX_BUCKET_SIZE;

/// Default minimum document count before switching from serial to parallel Rayon execution.
pub const DEFAULT_PARALLEL_MIN_DOCS: usize = 1_024;

/// Configuration for LSH band clustering, hot-bucket protection, optional `u16` non-transitive
/// rescue, and DSU parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClusterConfig {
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
    /// Minimum document count required before switching from serial to parallel DSU and cluster
    /// processing.
    pub parallel_min_docs: usize,
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            max_bucket_size: Some(DEFAULT_MAX_BUCKET_SIZE),
            hot_bucket_policy: HotBucketPolicy::Truncate,
            non_transitive_rescue_threshold: None,
            parallel_min_docs: DEFAULT_PARALLEL_MIN_DOCS,
        }
    }
}

impl ClusterConfig {
    /// Creates a default clustering configuration (`max_bucket_size = 10_000`, `Truncate`,
    /// rescue disabled, `parallel_min_docs = 1_024`).
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an upper bound on documents per LSH bucket (`None` disables capping).
    #[inline]
    pub const fn with_max_bucket_size(mut self, max_bucket_size: Option<usize>) -> Self {
        self.max_bucket_size = max_bucket_size;
        self
    }

    /// Sets the hot-bucket policy applied when a bucket exceeds [`Self::max_bucket_size`].
    #[inline]
    pub const fn with_hot_bucket_policy(mut self, policy: HotBucketPolicy) -> Self {
        self.hot_bucket_policy = policy;
        self
    }

    /// Enables `u16`-signature non-transitive rescue with minimum estimated Jaccard `min_jaccard`.
    #[inline]
    pub const fn with_non_transitive_rescue(mut self, min_jaccard: f64) -> Self {
        self.non_transitive_rescue_threshold = Some(min_jaccard);
        self
    }

    /// Sets the minimum document count required before switching to parallel execution.
    #[inline]
    pub const fn with_parallel_min_docs(mut self, min_docs: usize) -> Self {
        self.parallel_min_docs = min_docs;
        self
    }

    /// Validates clustering and rescue parameters (fail-closed).
    pub fn validate(&self) -> Result<()> {
        if matches!(self.max_bucket_size, Some(0)) {
            return Err(LanceDedupError::invalid_config(
                "cluster.max_bucket_size must be > 0 when set",
            ));
        }

        if let Some(threshold) = self.non_transitive_rescue_threshold {
            if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
                return Err(LanceDedupError::invalid_config(format!(
                    "cluster.non_transitive_rescue_threshold must be finite and in [0, 1], got {threshold}"
                )));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use corpus_dedup_fuzzy::HotBucketPolicy;
    use more_asserts::assert_gt;

    use super::{ClusterConfig, DEFAULT_MAX_BUCKET_SIZE, DEFAULT_PARALLEL_MIN_DOCS};

    #[test]
    fn cluster_config_defaults_validate_and_roundtrip_json() {
        assert_gt!(DEFAULT_MAX_BUCKET_SIZE, 0);
        assert_gt!(DEFAULT_PARALLEL_MIN_DOCS, 0);

        let default_cfg = ClusterConfig::new();
        assert_eq!(default_cfg.max_bucket_size, Some(DEFAULT_MAX_BUCKET_SIZE));
        assert_eq!(default_cfg.hot_bucket_policy, HotBucketPolicy::Truncate);
        assert_eq!(default_cfg.non_transitive_rescue_threshold, None);
        assert_eq!(default_cfg.parallel_min_docs, DEFAULT_PARALLEL_MIN_DOCS);
        default_cfg.validate().expect("default cluster config valid");

        let custom = ClusterConfig::new()
            .with_max_bucket_size(Some(2_048))
            .with_hot_bucket_policy(HotBucketPolicy::Skip)
            .with_non_transitive_rescue(0.75)
            .with_parallel_min_docs(512);
        custom.validate().expect("custom cluster config valid");

        let json = serde_json::to_string(&custom).expect("serialize ClusterConfig");
        let decoded: ClusterConfig =
            serde_json::from_str(&json).expect("deserialize ClusterConfig");
        assert_eq!(decoded, custom);
    }

    #[test]
    fn cluster_config_rejects_zero_bucket_cap_and_invalid_rescue_thresholds() {
        assert!(ClusterConfig::new()
            .with_max_bucket_size(Some(0))
            .validate()
            .is_err());
        ClusterConfig::new()
            .with_max_bucket_size(None)
            .validate()
            .expect("uncapped bucket size valid");

        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(ClusterConfig::new()
                .with_non_transitive_rescue(bad)
                .validate()
                .is_err());
        }
        for ok in [0.0, 0.5, 1.0] {
            ClusterConfig::new()
                .with_non_transitive_rescue(ok)
                .validate()
                .expect("boundary rescue threshold valid");
        }
    }
}
