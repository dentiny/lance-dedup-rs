//! MinHash LSH scalar index discovery, validation, live-row masking, streaming band merge, and
//! on-demand `u16` signature reading.

pub mod bands_reader;
pub mod live_mask;
pub mod locator;
pub mod sig_reader;

pub use bands_reader::{BandPosting, BandsMergeReader, DEFAULT_BAND_BATCH_ROWS};
pub use live_mask::LiveRowMask;
pub use locator::{locate_minhash_index, LocatedMinHashIndex, MinHashSegment};
pub use sig_reader::{estimate_jaccard_u16, fetch_signatures, FetchedSignatures};
