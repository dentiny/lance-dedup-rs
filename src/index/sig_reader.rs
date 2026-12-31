//! On-demand coalesced reader for Lance `signatures.lance` (`u16` MinHash signatures) and
//! `u16` estimated Jaccard similarity computation.

use std::collections::HashMap;
use std::ops::Range;
use std::pin::pin;

use futures::stream::{self, StreamExt, TryStreamExt};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::UInt16Type;
use lance::deps::arrow_array::Array;
use lance_index::scalar::minhash_lsh::{SIGNATURES_FILENAME, SIGNATURE_COL};

use crate::error::{LanceDedupError, Result};
use crate::index::locator::LocatedMinHashIndex;

/// Maximum row gap bridged when coalescing nearby signature lookups into one ranged read.
const DEFAULT_COALESCE_GAP_ROWS: usize = 64;

/// Maximum number of signature rows included in one coalesced ranged read.
const MAX_SIGNATURE_RANGE_ROWS: usize = 16_384;

/// Maximum concurrent ranged signature reads per segment.
const READ_CONCURRENCY: usize = 4;

/// Projection selecting only the fixed-width `signature` column from `signatures.lance`.
const SIGNATURE_PROJECTION: &[&str] = &[SIGNATURE_COL];

/// Compact flat buffer holding on-demand fetched `u16` MinHash signatures keyed by
/// `global_doc_idx`.
#[derive(Debug, Clone)]
pub struct FetchedSignatures {
    num_hashes: usize,
    /// Flat row-major storage of `len * num_hashes` `u16` signature values.
    values: Vec<u16>,
    /// Maps `global_doc_idx -> slot`, indexing `values[slot * num_hashes .. (slot + 1) * num_hashes]`.
    slots: HashMap<u32, usize>,
}

impl FetchedSignatures {
    fn with_capacity(num_hashes: usize, num_docs: usize) -> Self {
        Self {
            num_hashes,
            values: Vec::with_capacity(num_docs.saturating_mul(num_hashes)),
            slots: HashMap::with_capacity(num_docs),
        }
    }

    fn insert(&mut self, global_doc_idx: u32, signature: &[u16]) {
        let slot = self.values.len() / self.num_hashes;
        self.values.extend_from_slice(signature);
        self.slots.insert(global_doc_idx, slot);
    }

    /// Returns the `u16` MinHash signature slice for `global_doc_idx`, if fetched.
    #[inline]
    pub fn get(&self, global_doc_idx: u32) -> Option<&[u16]> {
        let &slot = self.slots.get(&global_doc_idx)?;
        let start = slot * self.num_hashes;
        Some(&self.values[start..start + self.num_hashes])
    }

    /// Number of `u16` MinHash values per signature (`k`).
    #[inline]
    pub const fn num_hashes(&self) -> usize {
        self.num_hashes
    }

    /// Number of distinct documents stored in this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` if no signatures are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn from_pairs(num_hashes: usize, entries: &[(u32, &[u16])]) -> Self {
        let mut fetched = Self::with_capacity(num_hashes, entries.len());
        for &(doc_idx, sig) in entries {
            assert_eq!(sig.len(), num_hashes);
            fetched.insert(doc_idx, sig);
        }
        fetched
    }
}

/// Estimates Jaccard similarity between two Lance `u16` MinHash signatures as `matches / k`.
///
/// Fails closed if either signature is empty or their lengths differ.
pub fn estimate_jaccard_u16(a: &[u16], b: &[u16]) -> Result<f64> {
    if a.is_empty() || a.len() != b.len() {
        return Err(LanceDedupError::invalid_index_format(format!(
            "cannot estimate Jaccard over u16 signatures of lengths {} and {}",
            a.len(),
            b.len()
        )));
    }
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    Ok(matches as f64 / a.len() as f64)
}

/// Fetches `u16` MinHash signatures on demand for the requested `global_doc_ids` across all
/// segments of `located`.
///
/// Requests are grouped by segment, sorted, deduplicated, and coalesced into bounded contiguous
/// row ranges so only multi-document cluster candidates incur signature I/O. Fails closed if any
/// `global_doc_idx` is out of bounds.
pub async fn fetch_signatures(
    located: &LocatedMinHashIndex,
    global_doc_ids: &[u32],
) -> Result<FetchedSignatures> {
    let num_hashes = located.params.num_hashes as usize;
    if num_hashes == 0 {
        return Err(LanceDedupError::invalid_index_format(
            "MinHash LSH index num_hashes must be > 0",
        ));
    }
    if global_doc_ids.is_empty() {
        return Ok(FetchedSignatures::with_capacity(num_hashes, 0));
    }

    let mut by_segment: Vec<Vec<u32>> = vec![Vec::new(); located.num_segments()];
    for &global_idx in global_doc_ids {
        let (seg_idx, local_doc_id) = located.resolve_global_doc(global_idx).ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "global_doc_idx {global_idx} out of bounds for {} indexed docs",
                located.total_indexed_docs()
            ))
        })?;
        by_segment[seg_idx].push(local_doc_id);
    }

    let mut unique_total = 0;
    for local_ids in &mut by_segment {
        local_ids.sort_unstable();
        local_ids.dedup();
        unique_total += local_ids.len();
    }

    let mut fetched = FetchedSignatures::with_capacity(num_hashes, unique_total);

    for (seg_idx, local_ids) in by_segment.into_iter().enumerate() {
        if local_ids.is_empty() {
            continue;
        }

        let seg = &located.segments[seg_idx];
        let ranges = coalesce_sorted_doc_ids(
            &local_ids,
            DEFAULT_COALESCE_GAP_ROWS,
            MAX_SIGNATURE_RANGE_ROWS,
        );

        let reader = seg.signatures_reader.clone();
        let mut range_stream = pin!(stream::iter(ranges)
            .map(move |range| {
                let reader = reader.clone();
                async move {
                    let batch = reader
                        .read_range(range.clone(), Some(SIGNATURE_PROJECTION))
                        .await?;
                    Ok::<_, LanceDedupError>((range, batch))
                }
            })
            .buffered(READ_CONCURRENCY));

        let mut id_cursor = 0;
        while let Some((range, batch)) = range_stream.try_next().await? {
            let expected_rows = range.end - range.start;
            if batch.num_rows() != expected_rows {
                return Err(LanceDedupError::invalid_index_format(format!(
                    "segment {} {SIGNATURES_FILENAME} range {range:?} returned {} rows, expected {expected_rows}",
                    seg.uuid,
                    batch.num_rows()
                )));
            }

            let sig_list = batch
                .column_by_name(SIGNATURE_COL)
                .and_then(|col| col.as_fixed_size_list_opt())
                .filter(|col| col.null_count() == 0)
                .ok_or_else(|| {
                    LanceDedupError::invalid_index_format(format!(
                        "segment {} {SIGNATURES_FILENAME} column '{SIGNATURE_COL}' must be non-null FixedSizeList",
                        seg.uuid
                    ))
                })?;

            if sig_list.value_length() as usize != num_hashes {
                return Err(LanceDedupError::invalid_index_format(format!(
                    "segment {} {SIGNATURES_FILENAME} width {} does not match num_hashes {num_hashes}",
                    seg.uuid,
                    sig_list.value_length()
                )));
            }

            let values_arr = sig_list
                .values()
                .as_primitive_opt::<UInt16Type>()
                .filter(|col| col.null_count() == 0)
                .ok_or_else(|| {
                    LanceDedupError::invalid_index_format(format!(
                        "segment {} {SIGNATURES_FILENAME} '{SIGNATURE_COL}' values must be non-null UInt16",
                        seg.uuid
                    ))
                })?;
            let raw_u16s = values_arr.values();

            while id_cursor < local_ids.len() && (local_ids[id_cursor] as usize) < range.end {
                let local_doc_id = local_ids[id_cursor];
                let rel = (local_doc_id as usize) - range.start;
                let val_start = sig_list.value_offset(rel) as usize;
                let val_end = val_start + num_hashes;
                if val_end > raw_u16s.len() {
                    return Err(LanceDedupError::invalid_index_format(format!(
                        "segment {} {SIGNATURES_FILENAME} value slice {val_start}..{val_end} out of bounds ({})",
                        seg.uuid,
                        raw_u16s.len()
                    )));
                }
                let global_idx = seg.global_offset + local_doc_id;
                fetched.insert(global_idx, &raw_u16s[val_start..val_end]);
                id_cursor += 1;
            }
        }
    }

    Ok(fetched)
}

/// Merges sorted, deduplicated `local_doc_ids` into contiguous `[start, end)` row ranges,
/// bridging small gaps up to `max_gap` rows while capping each range at `max_range_rows`.
fn coalesce_sorted_doc_ids(
    sorted_ids: &[u32],
    max_gap: usize,
    max_range_rows: usize,
) -> Vec<Range<usize>> {
    if sorted_ids.is_empty() {
        return Vec::new();
    }
    let max_range_rows = max_range_rows.max(1);
    let mut ranges = Vec::new();
    let mut start = sorted_ids[0] as usize;
    let mut end = start + 1;

    for &doc_id in &sorted_ids[1..] {
        let id = doc_id as usize;
        let gap = id.saturating_sub(end);
        let merged_len = (id + 1) - start;
        if gap <= max_gap && merged_len <= max_range_rows {
            end = id + 1;
        } else {
            ranges.push(start..end);
            start = id;
            end = id + 1;
        }
    }
    ranges.push(start..end);
    ranges
}

#[cfg(test)]
mod tests {
    use more_asserts::assert_lt;

    use super::{coalesce_sorted_doc_ids, estimate_jaccard_u16};

    #[test]
    fn estimate_jaccard_u16_handles_exact_partial_and_invalid_inputs() {
        let a = [1_u16, 2, 3, 4];
        let b = [1_u16, 2, 9, 8];
        let c = [5_u16, 6, 7, 8];

        assert_eq!(estimate_jaccard_u16(&a, &a).expect("identical"), 1.0);
        assert_eq!(estimate_jaccard_u16(&a, &c).expect("disjoint"), 0.0);
        let partial = estimate_jaccard_u16(&a, &b).expect("partial");
        assert_lt!((partial - 0.5).abs(), 1e-12);

        assert!(estimate_jaccard_u16(&[], &[]).is_err());
        assert!(estimate_jaccard_u16(&a, &[1_u16, 2]).is_err());
    }

    #[test]
    fn coalesce_sorted_doc_ids_merges_nearby_rows_and_respects_range_cap() {
        assert!(coalesce_sorted_doc_ids(&[], 64, 1024).is_empty());
        assert_eq!(coalesce_sorted_doc_ids(&[7], 64, 1024), vec![7..8]);
        assert_eq!(
            coalesce_sorted_doc_ids(&[1, 2, 5, 100, 101], 4, 100),
            vec![1..6, 100..102]
        );
        // Cap forces a split even when gap <= max_gap.
        assert_eq!(
            coalesce_sorted_doc_ids(&[0, 3, 6, 9], 4, 5),
            vec![0..4, 6..10]
        );
    }
}
