//! Deterministic cluster representative election and `u16`-signature non-transitive rescue.

use std::collections::HashMap;

use corpus_dedup_core::{DedupDecision, DedupTier, DocMeta, WinnerPolicy};

use crate::error::{LanceDedupError, Result};
use crate::index::{estimate_jaccard_u16, FetchedSignatures};

/// Summary counts returned when resolving one connected component.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClusterResolutionStats {
    /// Number of surviving representatives elected from this component.
    pub representatives: usize,
    /// Number of duplicate documents dropped from this component.
    pub duplicates: usize,
    /// Number of additional representatives promoted via non-transitive rescue
    /// (`representatives.saturating_sub(1)`).
    pub rescued: usize,
}

/// Resolves a single multi-document connected component (`members.len() >= 2`) into deterministic
/// [`DedupDecision`] entries written into `decisions` at each member's dense `global_doc_idx`.
///
/// - When `rescue_min_jaccard` is `None`, elects the single winning representative under `policy`
///   and flags all remaining members as [`DedupTier::Fuzzy`] duplicates.
/// - When `rescue_min_jaccard` is `Some(threshold)`, orders members canonically from most
///   preferred to least preferred under `policy`, verifies each candidate against accepted
///   representatives using Lance `u16` MinHash estimated Jaccard, and rescues any candidate whose
///   best estimated Jaccard falls below `threshold` by promoting it to an independent
///   representative (breaking false `A ≈ B, B ≈ C` transitive chains).
pub fn resolve_cluster_u16<P: WinnerPolicy>(
    members: &[u32],
    metas: &HashMap<u32, DocMeta>,
    signatures: Option<&FetchedSignatures>,
    policy: &P,
    rescue_min_jaccard: Option<f64>,
    decisions: &mut [DedupDecision],
) -> Result<ClusterResolutionStats> {
    if members.len() < 2 {
        return Ok(ClusterResolutionStats::default());
    }

    match rescue_min_jaccard {
        None => {
            let mut winner_idx = members[0];
            let mut winner_meta = require_meta(metas, winner_idx)?;
            for &cand in &members[1..] {
                let cand_meta = require_meta(metas, cand)?;
                if policy.is_better(cand_meta, winner_meta) {
                    winner_idx = cand;
                    winner_meta = cand_meta;
                }
            }

            let winner_id = winner_meta.id;
            let cluster_id = winner_id.as_u64();
            for &idx in members {
                let doc_id = require_meta(metas, idx)?.id;
                decisions[idx as usize] = if idx == winner_idx {
                    DedupDecision::representative(doc_id, cluster_id)
                } else {
                    DedupDecision::duplicate(doc_id, DedupTier::Fuzzy, cluster_id, winner_id)
                };
            }

            Ok(ClusterResolutionStats {
                representatives: 1,
                duplicates: members.len() - 1,
                rescued: 0,
            })
        }
        Some(min_jaccard) => {
            let sigs = signatures.ok_or_else(|| {
                LanceDedupError::invalid_config(
                    "u16 signatures must be loaded when non-transitive rescue is enabled",
                )
            })?;

            for &idx in members {
                let _ = require_meta(metas, idx)?;
            }

            // Canonical descending preference order ensures deterministic sub-clustering.
            let mut ordered: Vec<u32> = members.to_vec();
            ordered.sort_unstable_by(|&a, &b| policy.compare_deterministic(&metas[&b], &metas[&a]));

            let mut reps: Vec<u32> = Vec::with_capacity(4);
            let first = ordered[0];
            let first_id = metas[&first].id;
            decisions[first as usize] = DedupDecision::representative(first_id, first_id.as_u64());
            reps.push(first);

            let mut duplicates = 0;
            for &cand in &ordered[1..] {
                let cand_id = metas[&cand].id;
                let cand_sig = sigs.get(cand).ok_or_else(|| {
                    LanceDedupError::invalid_index_format(format!(
                        "missing u16 signature for global_doc_idx {cand}"
                    ))
                })?;

                let mut best_match: Option<(u32, f64)> = None;
                for &rep in &reps {
                    let rep_sig = sigs.get(rep).ok_or_else(|| {
                        LanceDedupError::invalid_index_format(format!(
                            "missing u16 signature for representative global_doc_idx {rep}"
                        ))
                    })?;
                    let sim = estimate_jaccard_u16(cand_sig, rep_sig)?;
                    if sim >= min_jaccard {
                        let replace = match best_match {
                            None => true,
                            Some((_, best_sim)) => sim > best_sim,
                        };
                        if replace {
                            best_match = Some((rep, sim));
                        }
                    }
                }

                match best_match {
                    Some((rep_idx, _)) => {
                        let rep_id = metas[&rep_idx].id;
                        decisions[cand as usize] = DedupDecision::duplicate(
                            cand_id,
                            DedupTier::Fuzzy,
                            rep_id.as_u64(),
                            rep_id,
                        );
                        duplicates += 1;
                    }
                    None => {
                        decisions[cand as usize] =
                            DedupDecision::representative(cand_id, cand_id.as_u64());
                        reps.push(cand);
                    }
                }
            }

            let representatives = reps.len();
            Ok(ClusterResolutionStats {
                representatives,
                duplicates,
                rescued: representatives.saturating_sub(1),
            })
        }
    }
}

fn require_meta(metas: &HashMap<u32, DocMeta>, global_doc_idx: u32) -> Result<&DocMeta> {
    metas.get(&global_doc_idx).ok_or_else(|| {
        LanceDedupError::invalid_index_format(format!(
            "missing projected metadata for global_doc_idx {global_doc_idx}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use corpus_dedup_core::{DedupDecision, DocId, DocMeta, LowestId};

    use crate::index::FetchedSignatures;

    use super::resolve_cluster_u16;

    #[test]
    fn u16_non_transitive_rescue_breaks_false_a_b_c_chain() {
        // A and B agree on 8/10 hashes (J=0.80); A and C agree on 3/10 (J=0.30).
        let sig_a = [0_u16, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let sig_b = [0_u16, 1, 2, 3, 4, 5, 6, 7, 100, 101];
        let sig_c = [0_u16, 1, 2, 200, 201, 202, 203, 204, 100, 101];

        let sigs = FetchedSignatures::from_pairs(
            10,
            &[
                (0, sig_a.as_slice()),
                (1, sig_b.as_slice()),
                (2, sig_c.as_slice()),
            ],
        );
        let metas = HashMap::from([
            (0, DocMeta::new(DocId(10), 100)),
            (1, DocMeta::new(DocId(20), 100)),
            (2, DocMeta::new(DocId(30), 100)),
        ]);

        let mut decisions = vec![
            DedupDecision::unique(DocId(10)),
            DedupDecision::unique(DocId(20)),
            DedupDecision::unique(DocId(30)),
        ];

        let stats = resolve_cluster_u16(
            &[0, 1, 2],
            &metas,
            Some(&sigs),
            &LowestId,
            Some(0.75),
            &mut decisions,
        )
        .expect("u16 rescue succeeds");

        assert_eq!(stats.representatives, 2);
        assert_eq!(stats.duplicates, 1);
        assert_eq!(stats.rescued, 1);

        assert!(!decisions[0].is_duplicate);
        assert_eq!(decisions[0].cluster_id, 10);
        assert!(decisions[1].is_duplicate);
        assert_eq!(decisions[1].duplicate_of, Some(DocId(10)));
        assert!(!decisions[2].is_duplicate);
        assert_eq!(decisions[2].cluster_id, 30);
    }
}
