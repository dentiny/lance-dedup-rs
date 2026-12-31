//! Streaming single-segment sequential reader and multi-segment S-way min-heap merge reader
//! over Lance MinHash LSH `bands.lance` index files.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::{UInt32Type, UInt64Type};
use lance::deps::arrow_array::{Array, UInt32Array, UInt64Array};
use lance_index::scalar::minhash_lsh::{BANDS_FILENAME, BAND_KEY_COL, DOC_ID_COL};
use lance_index::scalar::IndexReader;

use crate::error::{LanceDedupError, Result};
use crate::index::live_mask::LiveRowMask;
use crate::index::locator::LocatedMinHashIndex;

/// Default number of `(band_key, doc_id)` rows decoded per sequential batch (~3 MiB at 12 B/row).
pub const DEFAULT_BAND_BATCH_ROWS: usize = 262_144;

/// One active `(band_key, global_doc_idx)` posting streamed in ascending global order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandPosting {
    /// 64-bit Lance LSH band key (`band_id` in high 8 bits | 56-bit band hash).
    pub band_key: u64,
    /// Dense global document index across all segments (`global_offset + local_doc_id`).
    pub global_doc_idx: u32,
}

/// Zero-copy decoded batch from one segment's `bands.lance` file.
struct DecodedBandBatch {
    keys: UInt64Array,
    doc_ids: UInt32Array,
    pos: usize,
}

/// Sequential buffered cursor over one physical segment's `bands.lance`.
struct SegmentBandCursor {
    reader: Arc<dyn IndexReader>,
    global_offset: u32,
    num_docs: u32,
    total_rows: usize,
    next_row: usize,
    batch_rows: usize,
    current: Option<DecodedBandBatch>,
}

impl SegmentBandCursor {
    fn new(
        reader: Arc<dyn IndexReader>,
        global_offset: u32,
        num_docs: u32,
        total_rows: usize,
        batch_rows: usize,
    ) -> Self {
        Self {
            reader,
            global_offset,
            num_docs,
            total_rows,
            next_row: 0,
            batch_rows,
            current: None,
        }
    }

    async fn refill(&mut self) -> Result<bool> {
        if self.next_row >= self.total_rows {
            self.current = None;
            return Ok(false);
        }

        let end = (self.next_row + self.batch_rows).min(self.total_rows);
        let batch = self.reader.read_range(self.next_row..end, None).await?;
        self.next_row = end;

        let keys = batch
            .column_by_name(BAND_KEY_COL)
            .and_then(|col| col.as_primitive_opt::<UInt64Type>())
            .filter(|col| col.null_count() == 0)
            .ok_or_else(|| {
                LanceDedupError::invalid_index_format(format!(
                    "{BANDS_FILENAME} column '{BAND_KEY_COL}' must be non-null UInt64"
                ))
            })?;

        let doc_ids = batch
            .column_by_name(DOC_ID_COL)
            .and_then(|col| col.as_primitive_opt::<UInt32Type>())
            .filter(|col| col.null_count() == 0)
            .ok_or_else(|| {
                LanceDedupError::invalid_index_format(format!(
                    "{BANDS_FILENAME} column '{DOC_ID_COL}' must be non-null UInt32"
                ))
            })?;

        if keys.len() != doc_ids.len() {
            return Err(LanceDedupError::invalid_index_format(format!(
                "{BANDS_FILENAME} column length mismatch: {} keys vs {} doc_ids",
                keys.len(),
                doc_ids.len()
            )));
        }

        if keys.is_empty() {
            self.current = None;
            return Ok(false);
        }

        self.current = Some(DecodedBandBatch {
            keys: keys.clone(),
            doc_ids: doc_ids.clone(),
            pos: 0,
        });
        Ok(true)
    }

    async fn next_live(
        &mut self,
        live_mask: &LiveRowMask,
        all_live: bool,
    ) -> Result<Option<BandPosting>> {
        loop {
            if let Some(ref mut batch) = self.current {
                let keys = batch.keys.values();
                let doc_ids = batch.doc_ids.values();
                let len = keys.len();

                while batch.pos < len {
                    let idx = batch.pos;
                    batch.pos += 1;

                    let local_doc_id = doc_ids[idx];
                    if local_doc_id >= self.num_docs {
                        return Err(LanceDedupError::invalid_index_format(format!(
                            "{BANDS_FILENAME} local doc_id {local_doc_id} exceeds segment num_docs {}",
                            self.num_docs
                        )));
                    }

                    let global_doc_idx = self.global_offset + local_doc_id;
                    if all_live || live_mask.is_live(global_doc_idx as usize) {
                        return Ok(Some(BandPosting {
                            band_key: keys[idx],
                            global_doc_idx,
                        }));
                    }
                }
            }

            if !self.refill().await? {
                return Ok(None);
            }
        }
    }
}

enum MergeState {
    Empty,
    Single {
        cursor: Box<SegmentBandCursor>,
        peeked: Option<BandPosting>,
    },
    Multi {
        cursors: Vec<SegmentBandCursor>,
        heap: BinaryHeap<Reverse<(BandPosting, usize)>>,
    },
}

/// Streaming reader yielding active `(band_key, global_doc_idx)` postings in global ascending
/// order across all physical segments of a [`LocatedMinHashIndex`].
///
/// - When only one segment has band rows, streams sequentially without a heap.
/// - When multiple segments have band rows, performs an O(S)-memory S-way min-heap streaming
///   merge with zero external sorting.
/// - Automatically filters out deleted documents via [`LiveRowMask`], taking a zero-cost fast
///   path when no deletions exist.
pub struct BandsMergeReader<'a> {
    live_mask: &'a LiveRowMask,
    all_live: bool,
    state: MergeState,
}

impl<'a> BandsMergeReader<'a> {
    /// Opens a streaming reader over `located` using [`DEFAULT_BAND_BATCH_ROWS`].
    pub async fn open(located: &'a LocatedMinHashIndex) -> Result<Self> {
        Self::open_with_batch_rows(located, DEFAULT_BAND_BATCH_ROWS).await
    }

    /// Opens a streaming reader over `located` decoding `batch_rows` rows per segment read.
    pub async fn open_with_batch_rows(
        located: &'a LocatedMinHashIndex,
        batch_rows: usize,
    ) -> Result<Self> {
        if batch_rows == 0 {
            return Err(LanceDedupError::invalid_config(
                "band reader batch_rows must be > 0",
            ));
        }

        let live_mask = &located.live_mask;
        let all_live = live_mask.all_live_fast_path();

        let mut cursors: Vec<SegmentBandCursor> = located
            .segments
            .iter()
            .filter(|seg| seg.num_band_rows > 0 && seg.num_docs > 0)
            .map(|seg| {
                SegmentBandCursor::new(
                    seg.bands_reader.clone(),
                    seg.global_offset,
                    seg.num_docs,
                    seg.num_band_rows,
                    batch_rows,
                )
            })
            .collect();

        let state = match cursors.len() {
            0 => MergeState::Empty,
            1 => {
                let mut cursor = Box::new(cursors.pop().expect("single cursor exists"));
                let peeked = cursor.next_live(live_mask, all_live).await?;
                MergeState::Single { cursor, peeked }
            }
            n => {
                let mut heap = BinaryHeap::with_capacity(n);
                for (seg_idx, cursor) in cursors.iter_mut().enumerate() {
                    if let Some(first) = cursor.next_live(live_mask, all_live).await? {
                        heap.push(Reverse((first, seg_idx)));
                    }
                }
                MergeState::Multi { cursors, heap }
            }
        };

        Ok(Self {
            live_mask,
            all_live,
            state,
        })
    }

    /// Returns the next `band_key` without advancing the stream, or `None` if exhausted.
    #[inline]
    pub fn peek_band_key(&self) -> Option<u64> {
        match &self.state {
            MergeState::Empty => None,
            MergeState::Single { peeked, .. } => peeked.map(|p| p.band_key),
            MergeState::Multi { heap, .. } => heap.peek().map(|Reverse((p, _))| p.band_key),
        }
    }

    /// Pulls the next active [`BandPosting`] in global ascending `(band_key, global_doc_idx)` order.
    pub async fn next_posting(&mut self) -> Result<Option<BandPosting>> {
        match &mut self.state {
            MergeState::Empty => Ok(None),
            MergeState::Single { cursor, peeked } => {
                let Some(current) = peeked.take() else {
                    return Ok(None);
                };
                *peeked = cursor.next_live(self.live_mask, self.all_live).await?;
                Ok(Some(current))
            }
            MergeState::Multi { cursors, heap } => {
                let Some(Reverse((current, seg_idx))) = heap.pop() else {
                    return Ok(None);
                };
                if let Some(next) = cursors[seg_idx]
                    .next_live(self.live_mask, self.all_live)
                    .await?
                {
                    heap.push(Reverse((next, seg_idx)));
                }
                Ok(Some(current))
            }
        }
    }

    /// Clears `out` and fills it with up to `max_rows` active postings in ascending global order,
    /// returning the number of postings written (`0` when exhausted).
    pub async fn next_batch(
        &mut self,
        out: &mut Vec<BandPosting>,
        max_rows: usize,
    ) -> Result<usize> {
        out.clear();
        if max_rows == 0 {
            return Ok(0);
        }
        while out.len() < max_rows {
            let Some(posting) = self.next_posting().await? else {
                break;
            };
            out.push(posting);
        }
        Ok(out.len())
    }

    /// Clears `out_docs` and collects all active `global_doc_idx` values sharing the next
    /// `band_key` across all segments in ascending order, returning `Some(band_key)` or `None`
    /// when the stream is exhausted.
    pub async fn next_bucket(&mut self, out_docs: &mut Vec<u32>) -> Result<Option<u64>> {
        out_docs.clear();
        let Some(first) = self.next_posting().await? else {
            return Ok(None);
        };
        let target_key = first.band_key;
        out_docs.push(first.global_doc_idx);

        while self.peek_band_key() == Some(target_key) {
            let Some(posting) = self.next_posting().await? else {
                break;
            };
            out_docs.push(posting.global_doc_idx);
        }

        Ok(Some(target_key))
    }
}
