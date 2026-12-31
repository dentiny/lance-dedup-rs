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
