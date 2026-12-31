//! High-level read-only deduplication facade [`LanceTextDeduplicator`] and summary statistics.

use std::fmt;

use corpus_dedup_core::{BuiltInPolicy, WinnerPolicy};
use lance::Dataset;
use serde::{Deserialize, Serialize};

use crate::cluster::cluster_minhash_index_with_policy;
use crate::config::LanceDedupConfig;
use crate::error::Result;
use crate::index::{locate_minhash_index, LocatedMinHashIndex};
use crate::output::{build_decision_batch_reader, DecisionBatchReader};

/// Summary metadata of a validated Lance MinHash LSH scalar index on a dataset snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinHashIndexSummary {
    /// Logical index name in the dataset manifest.
    pub index_name: String,
    /// Indexed text column name.
    pub text_column: String,
    /// Number of physical segments comprising the index.
    pub num_segments: usize,
    /// Number of MinHash values per signature (`k`).
    pub num_hashes: u32,
    /// Number of LSH bands (`b`).
    pub num_bands: u32,
    /// Consecutive token shingle width.
    pub shingle_size: u32,
    /// Persisted signature generation version.
    pub signature_version: u32,
    /// Total indexed documents across all segments (live + deleted).
    pub total_indexed_docs: usize,
    /// Currently live indexed documents.
    pub live_indexed_docs: usize,
    /// Indexed documents masked out by deletion vectors or removed fragments.
    pub deleted_indexed_docs: usize,
    /// Total active fragments in the dataset snapshot.
    pub total_fragments: usize,
}

impl MinHashIndexSummary {
    fn from_located(located: &LocatedMinHashIndex) -> Self {
        Self {
            index_name: located.index_name.clone(),
            text_column: located.text_column.clone(),
            num_segments: located.num_segments(),
            num_hashes: located.params.num_hashes,
            num_bands: located.params.num_bands,
            shingle_size: located.params.shingle_size,
            signature_version: located.signature_version,
            total_indexed_docs: located.total_indexed_docs(),
            live_indexed_docs: located.live_indexed_docs(),
            deleted_indexed_docs: located.deleted_indexed_docs(),
            total_fragments: located.total_fragments,
        }
    }
}

/// End-to-end metrics collected during [`LanceTextDeduplicator::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanceDedupStats {
    /// Validated MinHash LSH index summary.
    pub index: MinHashIndexSummary,
    /// Distinct non-empty LSH band buckets scanned.
    pub buckets_scanned: usize,
    /// Buckets that exceeded [`crate::config::ClusterConfig::max_bucket_size`].
    pub hot_buckets_hit: usize,
    /// Total star-graph candidate edges emitted into the DSU.
    pub edges_emitted: usize,
    /// Multi-document connected components (`size >= 2`) before non-transitive rescue.
    pub multi_doc_components: usize,
    /// Indexed documents belonging to multi-document connected components (only these incur lazy
    /// metadata and optional signature I/O).
    pub candidate_docs: usize,
    /// Total live dataset rows emitted by [`LanceDedupOutput::batches`] (including tokenless rows).
    pub total_live_rows: u64,
    /// Surviving rows (`is_selected == true`).
    pub selected_rows: u64,
    /// Duplicate rows (`is_selected == false`).
    pub duplicate_rows: u64,
    /// Documents promoted back to representatives by `u16` non-transitive rescue.
    pub rescued_docs: usize,
}

/// Output produced by [`LanceTextDeduplicator::run`]: a streaming `_rowaddr`-aligned Arrow
/// [`DecisionBatchReader`] paired with end-to-end execution statistics.
pub struct LanceDedupOutput {
    /// Streaming Arrow `RecordBatchReader` aligned 1:1 with every live row in the dataset.
    pub batches: DecisionBatchReader,
    /// Summary metrics across index validation, LSH band merging, DSU clustering, and rescue.
    pub stats: LanceDedupStats,
}

impl fmt::Debug for LanceDedupOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceDedupOutput")
            .field("total_live_rows", &self.batches.total_live_rows())
            .field("stats", &self.stats)
            .finish()
    }
}

/// Pure read-only facade for zero-rehash corpus deduplication directly over a Lance dataset's
/// pre-built MinHash LSH scalar index.
///
/// Decoupled from any specific dataset handle so a single validated deduplicator can be reused
/// across datasets, branches, or snapshots without mutating the input [`Dataset`].
#[derive(Debug, Clone)]
pub struct LanceTextDeduplicator<P: WinnerPolicy = BuiltInPolicy> {
    config: LanceDedupConfig,
    policy: P,
}

impl LanceTextDeduplicator<BuiltInPolicy> {
    /// Creates a validated deduplicator using the built-in policy specified in `config.winner`.
    pub fn try_new(config: LanceDedupConfig) -> Result<Self> {
        config.validate()?;
        let policy = config.winner.policy;
        Ok(Self { config, policy })
    }
}

impl<P: WinnerPolicy> LanceTextDeduplicator<P> {
    /// Creates a validated deduplicator using an arbitrary custom [`WinnerPolicy`].
    pub fn with_policy(config: LanceDedupConfig, policy: P) -> Result<Self> {
        config.validate()?;
        Ok(Self { config, policy })
    }

    /// Returns the validated deduplication configuration.
    #[inline]
    pub const fn config(&self) -> &LanceDedupConfig {
        &self.config
    }

    /// Returns the configured winner-election policy.
    #[inline]
    pub const fn policy(&self) -> &P {
        &self.policy
    }

    /// Validates the pre-built MinHash LSH scalar index on `dataset` and returns its metadata
    /// summary without executing clustering.
    pub async fn inspect(&self, dataset: &Dataset) -> Result<MinHashIndexSummary> {
        let located = locate_minhash_index(dataset, &self.config.index).await?;
        Ok(MinHashIndexSummary::from_located(&located))
    }

    /// Executes zero-rehash MinHash LSH deduplication over `dataset` and returns a streaming
    /// `_rowaddr`-aligned Arrow [`DecisionBatchReader`] plus execution metrics.
    ///
    /// Never mutates `dataset`; callers decide how to persist or consume [`LanceDedupOutput::batches`].
    pub async fn run(&self, dataset: &Dataset) -> Result<LanceDedupOutput> {
        let located = locate_minhash_index(dataset, &self.config.index).await?;
        let index_summary = MinHashIndexSummary::from_located(&located);

        let cluster = cluster_minhash_index_with_policy(
            dataset,
            &located,
            &self.config.cluster,
            &self.config.winner,
            &self.policy,
        )
        .await?;

        let batches =
            build_decision_batch_reader(dataset, &cluster.decisions, &self.config.output).await?;

        let total_live_rows = batches.total_live_rows();
        let duplicate_rows = cluster.stats.duplicate_docs as u64;
        let selected_rows = total_live_rows.saturating_sub(duplicate_rows);

        let stats = LanceDedupStats {
            index: index_summary,
            buckets_scanned: cluster.stats.buckets_scanned,
            hot_buckets_hit: cluster.stats.hot_buckets_hit,
            edges_emitted: cluster.stats.edges_emitted,
            multi_doc_components: cluster.stats.multi_doc_components,
            candidate_docs: cluster.stats.candidate_docs,
            total_live_rows,
            selected_rows,
            duplicate_rows,
            rescued_docs: cluster.stats.rescued_docs,
        };

        Ok(LanceDedupOutput { batches, stats })
    }
}
