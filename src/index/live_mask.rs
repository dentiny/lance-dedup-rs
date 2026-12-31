//! Compact per-document live-row bitmask derived from Lance fragment deletion vectors.

/// Compact bitset recording which dense global indexed document IDs are currently live.
///
/// Uses 1 bit per indexed document so deleted rows are filtered out in O(1) during streaming
/// LSH band merging without holding a `Vec<bool>` or repeatedly querying deletion vectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveRowMask {
    words: Vec<u64>,
    len: usize,
    live_count: usize,
}

impl LiveRowMask {
    /// Creates an empty live mask pre-allocated for `capacity` documents.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            words: Vec::with_capacity(capacity.div_ceil(64)),
            len: 0,
            live_count: 0,
        }
    }

    /// Appends the liveness flag for the next sequential global document index.
    #[inline]
    pub fn push(&mut self, is_live: bool) {
        let idx = self.len;
        let word_idx = idx >> 6;
        if word_idx == self.words.len() {
            self.words.push(0);
        }
        if is_live {
            self.words[word_idx] |= 1_u64 << (idx & 63);
            self.live_count += 1;
        }
        self.len += 1;
    }

    /// Returns `true` if `global_doc_idx` is in bounds and currently live (not deleted).
    #[inline]
    pub fn is_live(&self, global_doc_idx: usize) -> bool {
        if global_doc_idx >= self.len {
            return false;
        }
        (self.words[global_doc_idx >> 6] & (1_u64 << (global_doc_idx & 63))) != 0
    }

    /// Total number of indexed documents tracked by this mask (live + deleted).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no indexed documents are tracked.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of currently live indexed documents.
    #[inline]
    pub const fn live_count(&self) -> usize {
        self.live_count
    }

    /// Number of indexed documents filtered out because their row or fragment was deleted.
    #[inline]
    pub const fn deleted_count(&self) -> usize {
        self.len - self.live_count
    }
}
