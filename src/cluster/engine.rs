//! Streaming star-graph edge emission, serial/parallel Union-Find clustering, lazy metadata
//! projection, and winner election over a validated Lance MinHash LSH index.

use std::collections::HashMap;

use corpus_dedup_core::{DedupDecision, DocId, WinnerPolicy};
use corpus_dedup_fuzzy::{CandidateEdge, HotBucketPolicy, ParallelDsu, SerialDsu};
use lance::Dataset;

use crate::cluster::metadata::{project_candidate_metadata, ProjectionSpec};
use crate::cluster::rescue::resolve_cluster_u16;
use crate::config::{ClusterConfig, WinnerConfig};
use crate::error::Result;
use crate::index::{fetch_signatures, BandsMergeReader, LocatedMinHashIndex};

/// Number of star-graph edges buffered before dispatching a parallel batch into [`ParallelDsu`].
const PARALLEL_EDGE_BATCH: usize = 65_536;

/// Execution metrics collected during LSH band streaming, DSU clustering, and winner election.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClusterEngineStats {
    /// Total indexed documents across all physical segments (live + deleted).
    pub total_indexed_docs: usize,
    /// Live indexed documents evaluated for deduplication.
    pub live_indexed_docs: usize,
    /// Indexed documents skipped because their row or fragment was deleted.
    pub deleted_indexed_docs: usize,
    /// Distinct non-empty LSH band buckets scanned.
    pub buckets_scanned: usize,
    /// Number of buckets that exceeded [`ClusterConfig::max_bucket_size`].
    pub hot_buckets_hit: usize,
    /// Total star-graph candidate edges emitted into the DSU.
    pub edges_emitted: usize,
    /// Multi-document connected components (`size >= 2`) before non-transitive rescue.
    pub multi_doc_components: usize,
    /// Documents belonging to multi-document connected components (only these incur lazy
    /// metadata and optional signature I/O).
    pub candidate_docs: usize,
    /// Live unique and elected representative documents (`!is_duplicate`).
    pub selected_docs: usize,
    /// Live documents flagged as duplicates (`is_duplicate`).
    pub duplicate_docs: usize,
    /// Documents promoted back to representatives by `u16` non-transitive rescue.
    pub rescued_docs: usize,
}

/// Complete clustering outcome aligned with every live indexed document in ascending physical
/// `_rowaddr` order (`decision.doc_id == DocId(row_addr)`).
#[derive(Debug, Clone)]
pub struct ClusterResult {
    /// Deduplication decisions for all live indexed documents, sorted by ascending `_rowaddr`.
    pub decisions: Vec<DedupDecision>,
    /// Execution metrics across streaming merge, Union-Find, metadata projection, and rescue.
    pub stats: ClusterEngineStats,
}

/// Runs zero-rehash MinHash LSH clustering using the built-in winner policy in `winner_cfg`.
pub async fn cluster_minhash_index(
    dataset: &Dataset,
    located: &LocatedMinHashIndex,
    cluster_cfg: &ClusterConfig,
    winner_cfg: &WinnerConfig,
) -> Result<ClusterResult> {
    cluster_minhash_index_with_policy(
        dataset,
        located,
        cluster_cfg,
        winner_cfg,
        &winner_cfg.policy,
    )
    .await
}

/// Runs zero-rehash MinHash LSH clustering using a custom [`WinnerPolicy`] implementation.
///
/// Streams sorted `(band_key, global_doc_idx)` buckets directly from `bands.lance` (using single-
/// segment sequential streaming or multi-segment S-way min-heap merge), emits star-graph edges
/// into [`SerialDsu`] or [`ParallelDsu`], lazily projects metadata and optional `u16` signatures
/// only for multi-document connected components, and elects deterministic winners.
pub async fn cluster_minhash_index_with_policy<P: WinnerPolicy>(
    dataset: &Dataset,
    located: &LocatedMinHashIndex,
    cluster_cfg: &ClusterConfig,
    winner_cfg: &WinnerConfig,
    policy: &P,
) -> Result<ClusterResult> {
    cluster_cfg.validate()?;
    winner_cfg.validate()?;

    let total_docs = located.total_indexed_docs();
    let live_docs = located.live_indexed_docs();
    let deleted_docs = located.deleted_indexed_docs();

    let mut stats = ClusterEngineStats {
        total_indexed_docs: total_docs,
        live_indexed_docs: live_docs,
        deleted_indexed_docs: deleted_docs,
        ..ClusterEngineStats::default()
    };

    if live_docs == 0 {
        return Ok(ClusterResult {
            decisions: Vec::new(),
            stats,
        });
    }

    let mut reader = BandsMergeReader::open(located).await?;
    let use_parallel = total_docs >= cluster_cfg.parallel_min_docs;

    let roots = if use_parallel {
        let dsu = ParallelDsu::new(total_docs)?;
        let mut edge_buf = Vec::with_capacity(PARALLEL_EDGE_BATCH);
        let mut bucket_docs = Vec::new();

        while reader.next_bucket(&mut bucket_docs).await?.is_some() {
            stats.buckets_scanned += 1;
            if !apply_hot_bucket_policy(&mut bucket_docs, cluster_cfg, &mut stats) {
                continue;
            }
            let hub = bucket_docs[0];
            for &other in &bucket_docs[1..] {
                edge_buf.push(CandidateEdge::new(hub, other));
                stats.edges_emitted += 1;
                if edge_buf.len() >= PARALLEL_EDGE_BATCH {
                    dsu.union_edges_par(&edge_buf);
                    edge_buf.clear();
                }
            }
        }
        if !edge_buf.is_empty() {
            dsu.union_edges_par(&edge_buf);
        }
        dsu.into_components()
    } else {
        let mut dsu = SerialDsu::new(total_docs)?;
        let mut bucket_docs = Vec::new();

        while reader.next_bucket(&mut bucket_docs).await?.is_some() {
            stats.buckets_scanned += 1;
            if !apply_hot_bucket_policy(&mut bucket_docs, cluster_cfg, &mut stats) {
                continue;
            }
            let hub = bucket_docs[0];
            for &other in &bucket_docs[1..] {
                dsu.union(hub, other);
                stats.edges_emitted += 1;
            }
        }
        dsu.into_components()
    };

    // Group only multi-document connected components (singletons pass through with zero I/O).
    let mut comp_counts = vec![0_u32; total_docs];
    for &root in &roots {
        comp_counts[root as usize] += 1;
    }

    let mut components: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut candidate_docs = Vec::new();
    for (idx, &root) in roots.iter().enumerate() {
        if comp_counts[root as usize] >= 2 {
            let doc_idx = idx as u32;
            candidate_docs.push(doc_idx);
            components
                .entry(root)
                .or_insert_with(|| Vec::with_capacity(comp_counts[root as usize] as usize))
                .push(doc_idx);
        }
    }

    stats.multi_doc_components = components.len();
    stats.candidate_docs = candidate_docs.len();

    // Initialize every indexed document as a singleton unique decision keyed by `_rowaddr`.
    let mut all_decisions: Vec<DedupDecision> = located
        .doc_row_addrs
        .iter()
        .map(|&row_addr| DedupDecision::unique(DocId(row_addr)))
        .collect();

    if !components.is_empty() {
        let spec = ProjectionSpec::from_winner_config(winner_cfg, &located.text_column)?;
        let metas = project_candidate_metadata(dataset, located, &spec, &candidate_docs).await?;

        let signatures = if cluster_cfg.non_transitive_rescue_threshold.is_some() {
            Some(fetch_signatures(located, &candidate_docs).await?)
        } else {
            None
        };

        for members in components.values() {
            let res = resolve_cluster_u16(
                members,
                &metas,
                signatures.as_ref(),
                policy,
                cluster_cfg.non_transitive_rescue_threshold,
                &mut all_decisions,
            )?;
            stats.duplicate_docs += res.duplicates;
            stats.rescued_docs += res.rescued;
        }
    }

    // Filter out deleted rows (zero copy when no deletions exist) and order by `_rowaddr`.
    let mut live_decisions = if located.live_mask.all_live_fast_path() {
        all_decisions
    } else {
        all_decisions
            .into_iter()
            .enumerate()
            .filter_map(|(idx, decision)| located.live_mask.is_live(idx).then_some(decision))
            .collect()
    };

    live_decisions.sort_unstable_by_key(|d| d.doc_id);
    stats.selected_docs = live_decisions.len() - stats.duplicate_docs;

    Ok(ClusterResult {
        decisions: live_decisions,
        stats,
    })
}

/// Applies [`ClusterConfig::max_bucket_size`] and [`HotBucketPolicy`] to a sorted bucket,
/// returning `true` if star edges should be emitted from `bucket_docs`.
#[inline]
fn apply_hot_bucket_policy(
    bucket_docs: &mut Vec<u32>,
    cluster_cfg: &ClusterConfig,
    stats: &mut ClusterEngineStats,
) -> bool {
    if bucket_docs.len() < 2 {
        return false;
    }
    if let Some(cap) = cluster_cfg.max_bucket_size {
        if bucket_docs.len() > cap {
            stats.hot_buckets_hit += 1;
            match cluster_cfg.hot_bucket_policy {
                HotBucketPolicy::Skip => return false,
                HotBucketPolicy::Truncate => {
                    bucket_docs.truncate(cap);
                    if bucket_docs.len() < 2 {
                        return false;
                    }
                }
            }
        }
    }
    true
}
