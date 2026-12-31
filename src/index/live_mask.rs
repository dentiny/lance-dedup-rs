//! Zero-cost-when-clean per-document live-row mask derived from Lance fragment deletion vectors.

/// Tracks which dense global indexed document IDs are currently live.
///
/// When no indexed documents are deleted, this stays in a zero-allocation `AllLive` fast path
/// where [`Self::is_live`] is a single bounds check (`idx < len`) and [`Self::all_live_fast_path`]
/// lets hot streaming loops skip per-document filtering altogether. A compact 1-bit/doc bitset is allocated
/// lazily only when deleted rows actually exist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveRowMask {
    repr: LiveMaskRepr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LiveMaskRepr {
    /// Zero-allocation fast path when every indexed document `0..len` is live.
    AllLive { len: usize },
    /// Compact 1-bit/doc bitset allocated only when at least one indexed document is deleted.
    Bitset {
        words: Vec<u64>,
        len: usize,
        live_count: usize,
    },
}

impl Default for LiveRowMask {
    fn default() -> Self {
        Self::all_live(0)
    }
}

impl LiveRowMask {
    /// Creates a zero-allocation mask marking all `len` documents (`0..len`) as live.
    #[inline]
    pub const fn all_live(len: usize) -> Self {
        Self {
            repr: LiveMaskRepr::AllLive { len },
        }
    }

    /// Appends the liveness flag for the next sequential global document index.
    ///
    /// Remains zero-allocation in the `AllLive` fast path until the first `false` is pushed.
    #[inline]
    pub fn push(&mut self, is_live: bool) {
        match &mut self.repr {
            LiveMaskRepr::AllLive { len } => {
                if is_live {
                    *len += 1;
                } else {
                    let prev_len = *len;
                    let full_words = prev_len >> 6;
                    let rem_bits = prev_len & 63;
                    let mut words = Vec::with_capacity(full_words + 1);
                    words.resize(full_words, u64::MAX);
                    words.push((1_u64 << rem_bits) - 1);
                    self.repr = LiveMaskRepr::Bitset {
                        words,
                        len: prev_len + 1,
                        live_count: prev_len,
                    };
                }
            }
            LiveMaskRepr::Bitset {
                words,
                len,
                live_count,
            } => {
                let idx = *len;
                let word_idx = idx >> 6;
                if word_idx == words.len() {
                    words.push(0);
                }
                if is_live {
                    words[word_idx] |= 1_u64 << (idx & 63);
                    *live_count += 1;
                }
                *len += 1;
            }
        }
    }

    /// Returns `true` if every tracked indexed document is live (zero-cost fast path active).
    #[inline]
    pub const fn all_live_fast_path(&self) -> bool {
        matches!(self.repr, LiveMaskRepr::AllLive { .. })
    }

    /// Returns `true` if `global_doc_idx` is in bounds and currently live (not deleted).
    #[inline]
    pub fn is_live(&self, global_doc_idx: usize) -> bool {
        match &self.repr {
            LiveMaskRepr::AllLive { len } => global_doc_idx < *len,
            LiveMaskRepr::Bitset { words, len, .. } => {
                if global_doc_idx >= *len {
                    return false;
                }
                (words[global_doc_idx >> 6] & (1_u64 << (global_doc_idx & 63))) != 0
            }
        }
    }

    /// Total number of indexed documents tracked by this mask (live + deleted).
    #[inline]
    pub const fn len(&self) -> usize {
        match self.repr {
            LiveMaskRepr::AllLive { len } | LiveMaskRepr::Bitset { len, .. } => len,
        }
    }

    /// Returns `true` if no indexed documents are tracked.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of currently live indexed documents.
    #[inline]
    pub const fn live_count(&self) -> usize {
        match self.repr {
            LiveMaskRepr::AllLive { len } => len,
            LiveMaskRepr::Bitset { live_count, .. } => live_count,
        }
    }

    /// Number of indexed documents filtered out because their row or fragment was deleted.
    #[inline]
    pub const fn deleted_count(&self) -> usize {
        self.len() - self.live_count()
    }
}
