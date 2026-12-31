//! Discovery, fail-closed validation, `_rowaddr` mapping, and live-row masking for Lance
//! MinHash LSH scalar indexes.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use corpus_dedup_core::check_u32_capacity;
use lance::dataset::index::LanceIndexStoreExt;
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::UInt64Type;
use lance::deps::arrow_array::Array;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::ROW_ADDR;
use lance_index::pb::MinHashLshIndexDetails;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::minhash_lsh::{
    MinHashLshIndexParams, BANDS_FILENAME, BAND_KEY_COL, DOC_ID_COL, MINHASH_LSH_INDEX_VERSION,
    SIGNATURES_FILENAME, SIGNATURE_COL,
};
use lance_index::scalar::{IndexReader, IndexStore};
use lance_index::IndexCriteria;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::config::IndexConfig;
use crate::error::{LanceDedupError, Result};
use crate::index::live_mask::LiveRowMask;

/// Schema metadata key recording the on-disk MinHash LSH file format version.
const INDEX_VERSION_META_KEY: &str = "minhash_lsh_index_version";

/// Schema metadata key recording the document count stored in `bands.lance`.
const NUM_DOCS_META_KEY: &str = "minhash_lsh_num_docs";

/// Number of `_rowaddr` entries read per sequential batch from `signatures.lance`.
const ROW_ADDR_BATCH_ROWS: usize = 65_536;

/// One validated physical segment of a Lance MinHash LSH scalar index.
pub struct MinHashSegment {
    /// Unique identifier of this physical index segment.
    pub uuid: Uuid,
    /// Starting global dense document index for this segment (`global_idx = global_offset + local_doc_id`).
    pub global_offset: u32,
    /// Number of indexed documents stored in this segment's `signatures.lance`.
    pub num_docs: u32,
    /// Total `(band_key, doc_id)` rows in this segment's `bands.lance`.
    pub num_band_rows: usize,
    /// Fragment IDs covered by this segment according to the dataset manifest.
    pub fragment_bitmap: RoaringBitmap,
    /// Opened reader for this segment's sorted `bands.lance` file.
    pub bands_reader: Arc<dyn IndexReader>,
    /// Opened reader for this segment's fixed-width `signatures.lance` file.
    pub signatures_reader: Arc<dyn IndexReader>,
}

impl fmt::Debug for MinHashSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MinHashSegment")
            .field("uuid", &self.uuid)
            .field("global_offset", &self.global_offset)
            .field("num_docs", &self.num_docs)
            .field("num_band_rows", &self.num_band_rows)
            .field("covered_fragments", &self.fragment_bitmap.len())
            .finish()
    }
}

/// Validated logical MinHash LSH index across one or more physical Lance segments, together with
/// its global dense document-to-`_rowaddr` mapping and active deletion-vector live mask.
#[derive(Debug)]
pub struct LocatedMinHashIndex {
    /// Logical index name in the Lance dataset manifest.
    pub index_name: String,
    /// Indexed text column name.
    pub text_column: String,
    /// Shared MinHash LSH parameters verified to match across every segment.
    pub params: MinHashLshIndexParams,
    /// Shared signature generation version verified to match across every segment.
    pub signature_version: u32,
    /// Ordered physical segments comprising the logical MinHash LSH index.
    pub segments: Vec<MinHashSegment>,
    /// Dense mapping `global_doc_idx -> _rowaddr` across all segments.
    pub doc_row_addrs: Vec<u64>,
    /// Live-row mask indicating which global document indices are currently live.
    pub live_mask: LiveRowMask,
    /// Total number of active fragments in the dataset snapshot.
    pub total_fragments: usize,
}

impl LocatedMinHashIndex {
    /// Number of physical segments in this MinHash LSH index.
    #[inline]
    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }

    /// Total number of indexed documents across all segments (live + deleted).
    #[inline]
    pub fn total_indexed_docs(&self) -> usize {
        self.doc_row_addrs.len()
    }

    /// Number of currently live indexed documents.
    #[inline]
    pub const fn live_indexed_docs(&self) -> usize {
        self.live_mask.live_count()
    }

    /// Number of indexed documents masked out by fragment deletion vectors or removed fragments.
    #[inline]
    pub const fn deleted_indexed_docs(&self) -> usize {
        self.live_mask.deleted_count()
    }

    /// Returns the physical Lance `_rowaddr` for `global_doc_idx`, or `None` if out of bounds.
    #[inline]
    pub fn row_addr(&self, global_doc_idx: u32) -> Option<u64> {
        self.doc_row_addrs.get(global_doc_idx as usize).copied()
    }

    /// Returns `true` if `global_doc_idx` is in bounds and currently live (not deleted).
    #[inline]
    pub fn is_live(&self, global_doc_idx: u32) -> bool {
        self.live_mask.is_live(global_doc_idx as usize)
    }

    /// Maps `(segment_idx, local_doc_id)` to its dense `global_doc_idx`, or `None` if out of range.
    #[inline]
    pub fn global_doc_idx(&self, segment_idx: usize, local_doc_id: u32) -> Option<u32> {
        let seg = self.segments.get(segment_idx)?;
        if local_doc_id >= seg.num_docs {
            return None;
        }
        seg.global_offset.checked_add(local_doc_id)
    }

    /// Resolves `global_doc_idx` back to `(segment_idx, local_doc_id)` in O(log S) time.
    #[inline]
    pub fn resolve_global_doc(&self, global_doc_idx: u32) -> Option<(usize, u32)> {
        let target = u64::from(global_doc_idx);
        let seg_idx = self.segments.partition_point(|seg| {
            u64::from(seg.global_offset) + u64::from(seg.num_docs) <= target
        });
        let seg = self.segments.get(seg_idx)?;
        let local_doc_id = global_doc_idx.checked_sub(seg.global_offset)?;
        if local_doc_id < seg.num_docs {
            Some((seg_idx, local_doc_id))
        } else {
            None
        }
    }
}

/// Active fragment row-bound and optional deletion vector used to compute row liveness.
struct FragmentLiveState {
    physical_rows: u32,
    deletion_vector: Option<Arc<DeletionVector>>,
}

impl FragmentLiveState {
    #[inline]
    fn is_live(&self, row_offset: u32) -> bool {
        row_offset < self.physical_rows
            && self
                .deletion_vector
                .as_ref()
                .is_none_or(|dv| !dv.contains(row_offset))
    }
}

/// Locates and validates the MinHash LSH scalar index on `config.text_column`, verifies segment
/// parameter consistency and full fragment coverage (fail-closed), opens every segment's
/// `bands.lance` and `signatures.lance` readers, and builds the dense `_rowaddr` map and
/// live-row mask (zero-cost when no deletions exist).
pub async fn locate_minhash_index(
    dataset: &Dataset,
    config: &IndexConfig,
) -> Result<LocatedMinHashIndex> {
    config.validate()?;

    if dataset.schema().field(&config.text_column).is_none() {
        return Err(LanceDedupError::MissingColumn {
            column: config.text_column.clone(),
        });
    }

    let Some(primary_meta) = dataset
        .load_scalar_index(
            IndexCriteria::default()
                .for_column(&config.text_column)
                .supports_minhash(),
        )
        .await?
    else {
        return Err(LanceDedupError::MissingMinHashIndex {
            dataset_uri: dataset.uri().to_string(),
            text_column: config.text_column.clone(),
        });
    };

    let index_name = primary_meta.name;
    let segments_meta = dataset.load_indices_by_name(&index_name).await?;
    if segments_meta.is_empty() {
        return Err(LanceDedupError::MissingMinHashIndex {
            dataset_uri: dataset.uri().to_string(),
            text_column: config.text_column.clone(),
        });
    }

    let (params, signature_version) =
        validate_segment_consistency(&config.text_column, &segments_meta)?;

    let unindexed = dataset.unindexed_fragments(&index_name).await?;
    if !unindexed.is_empty() {
        let mut uncovered_fragment_ids = Vec::with_capacity(unindexed.len());
        for fragment in unindexed {
            let frag_id = u32::try_from(fragment.id).map_err(|_| {
                LanceDedupError::invalid_index_format(format!(
                    "fragment id {} does not fit in u32",
                    fragment.id
                ))
            })?;
            uncovered_fragment_ids.push(frag_id);
        }
        uncovered_fragment_ids.sort_unstable();
        return Err(LanceDedupError::UncoveredFragments {
            text_column: config.text_column.clone(),
            uncovered_fragment_ids,
        });
    }

    let total_fragments = dataset.fragments().len();
    let frag_live_map = if all_indexed_fragments_clean(dataset, &segments_meta) {
        None
    } else {
        Some(load_fragment_live_states(dataset).await?)
    };

    let mut segments = Vec::with_capacity(segments_meta.len());
    let mut doc_row_addrs = Vec::new();
    let mut live_mask = LiveRowMask::default();
    let mut total_docs: usize = 0;

    for seg_meta in &segments_meta {
        let store = LanceIndexStore::from_dataset_for_existing(dataset, seg_meta).await?;
        let bands_reader = store.open_index_file(BANDS_FILENAME).await?;
        let signatures_reader = store.open_index_file(SIGNATURES_FILENAME).await?;

        validate_segment_files(
            seg_meta.uuid,
            bands_reader.as_ref(),
            signatures_reader.as_ref(),
        )?;

        let seg_num_docs = signatures_reader.num_rows();
        let seg_num_docs_u32 = u32::try_from(seg_num_docs).map_err(|_| {
            LanceDedupError::invalid_index_format(format!(
                "segment {} has {seg_num_docs} documents, exceeding u32::MAX",
                seg_meta.uuid
            ))
        })?;

        let next_total = total_docs.checked_add(seg_num_docs).ok_or_else(|| {
            LanceDedupError::invalid_index_format("total indexed document count overflowed usize")
        })?;
        check_u32_capacity(next_total)?;

        let global_offset = total_docs as u32;
        doc_row_addrs.reserve(seg_num_docs);

        if seg_num_docs > 0 {
            read_segment_row_addrs(
                seg_meta.uuid,
                signatures_reader.as_ref(),
                seg_num_docs,
                frag_live_map.as_ref(),
                &mut doc_row_addrs,
                &mut live_mask,
            )
            .await?;
        }

        total_docs = next_total;
        segments.push(MinHashSegment {
            uuid: seg_meta.uuid,
            global_offset,
            num_docs: seg_num_docs_u32,
            num_band_rows: bands_reader.num_rows(),
            fragment_bitmap: seg_meta.fragment_bitmap.clone().unwrap_or_default(),
            bands_reader,
            signatures_reader,
        });
    }

    if frag_live_map.is_none() {
        live_mask = LiveRowMask::all_live(total_docs);
    }

    Ok(LocatedMinHashIndex {
        index_name,
        text_column: config.text_column.clone(),
        params,
        signature_version,
        segments,
        doc_row_addrs,
        live_mask,
        total_fragments,
    })
}

/// Returns `true` when every fragment referenced by every segment is active in the manifest and
/// has no deletion file, allowing the locator to skip all deletion-vector I/O and per-row mask
/// evaluation.
fn all_indexed_fragments_clean(
    dataset: &Dataset,
    segments_meta: &[lance::table::format::IndexMetadata],
) -> bool {
    let active_clean: HashMap<u32, bool> = dataset
        .fragments()
        .iter()
        .filter_map(|frag| {
            let frag_id = u32::try_from(frag.id).ok()?;
            Some((frag_id, frag.deletion_file.is_none()))
        })
        .collect();

    segments_meta.iter().all(|seg| {
        seg.fragment_bitmap.as_ref().is_some_and(|bitmap| {
            bitmap
                .iter()
                .all(|frag_id| active_clean.get(&frag_id).copied().unwrap_or(false))
        })
    })
}

/// Verifies that every physical segment carries valid `MinHashLshIndexDetails` with identical
/// `(num_hashes, num_bands, shingle_size, tokenizer, signature_version)`.
fn validate_segment_consistency(
    text_column: &str,
    segments_meta: &[lance::table::format::IndexMetadata],
) -> Result<(MinHashLshIndexParams, u32)> {
    let mut expected: Option<(MinHashLshIndexParams, u32, Uuid)> = None;

    for seg in segments_meta {
        let details_any = seg.index_details.as_deref().ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "MinHash LSH segment {} on column '{text_column}' is missing index details",
                seg.uuid
            ))
        })?;

        let details = details_any
            .to_msg::<MinHashLshIndexDetails>()
            .map_err(|err| {
                LanceDedupError::invalid_index_format(format!(
                    "segment {} on column '{text_column}' failed to decode MinHashLshIndexDetails: {err}",
                    seg.uuid
                ))
            })?;

        let params = MinHashLshIndexParams::from_details_any(details_any)?;

        if let Some((ref first_params, first_sig_ver, first_uuid)) = expected {
            if details.signature_version != first_sig_ver {
                return Err(LanceDedupError::inconsistent_segments(
                    text_column,
                    format!(
                        "segment {} has signature_version {}, expected {} (from segment {})",
                        seg.uuid, details.signature_version, first_sig_ver, first_uuid
                    ),
                ));
            }
            if params != *first_params {
                return Err(LanceDedupError::inconsistent_segments(
                    text_column,
                    format!(
                        "segment {} parameters {params:?} differ from segment {} parameters {first_params:?}",
                        seg.uuid, first_uuid
                    ),
                ));
            }
        } else {
            expected = Some((params, details.signature_version, seg.uuid));
        }
    }

    let (params, sig_ver, _) = expected.ok_or_else(|| {
        LanceDedupError::invalid_index_format(format!(
            "MinHash LSH index on column '{text_column}' has no segments"
        ))
    })?;

    Ok((params, sig_ver))
}

/// Loads physical row bounds and deletion vectors for every active fragment in the dataset.
async fn load_fragment_live_states(dataset: &Dataset) -> Result<HashMap<u32, FragmentLiveState>> {
    let fragments = dataset.get_fragments();
    let mut map = HashMap::with_capacity(fragments.len());

    for fragment in fragments {
        let frag_id = u32::try_from(fragment.id()).map_err(|_| {
            LanceDedupError::invalid_index_format(format!(
                "fragment id {} does not fit in u32",
                fragment.id()
            ))
        })?;
        let physical_rows = u32::try_from(fragment.physical_rows().await?).map_err(|_| {
            LanceDedupError::invalid_index_format(format!(
                "fragment {frag_id} physical row count does not fit in u32"
            ))
        })?;
        let deletion_vector = if fragment.metadata().deletion_file.is_some() {
            fragment.get_deletion_vector().await?
        } else {
            None
        };
        map.insert(
            frag_id,
            FragmentLiveState {
                physical_rows,
                deletion_vector,
            },
        );
    }

    Ok(map)
}

/// Validates schema columns and metadata invariants on `bands.lance` and `signatures.lance`.
fn validate_segment_files(
    seg_uuid: Uuid,
    bands_reader: &dyn IndexReader,
    signatures_reader: &dyn IndexReader,
) -> Result<()> {
    let bands_schema = bands_reader.schema();
    if bands_schema.field(BAND_KEY_COL).is_none() || bands_schema.field(DOC_ID_COL).is_none() {
        return Err(LanceDedupError::invalid_index_format(format!(
            "segment {seg_uuid} {BANDS_FILENAME} must contain '{BAND_KEY_COL}' and '{DOC_ID_COL}'"
        )));
    }

    let sig_schema = signatures_reader.schema();
    if sig_schema.field(ROW_ADDR).is_none() {
        return Err(LanceDedupError::invalid_index_format(format!(
            "segment {seg_uuid} {SIGNATURES_FILENAME} is missing '{ROW_ADDR}' (legacy row-id domain segments must be rebuilt)"
        )));
    }
    if sig_schema.field(SIGNATURE_COL).is_none() {
        return Err(LanceDedupError::invalid_index_format(format!(
            "segment {seg_uuid} {SIGNATURES_FILENAME} is missing '{SIGNATURE_COL}'"
        )));
    }

    let bands_ver =
        parse_optional_u32_meta(&bands_schema.metadata, INDEX_VERSION_META_KEY, seg_uuid)?;
    let sig_ver = parse_optional_u32_meta(&sig_schema.metadata, INDEX_VERSION_META_KEY, seg_uuid)?;
    if let (Some(bv), Some(sv)) = (bands_ver, sig_ver) {
        if bv > MINHASH_LSH_INDEX_VERSION || sv > MINHASH_LSH_INDEX_VERSION {
            return Err(LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} format version ({bv}, {sv}) exceeds supported version {MINHASH_LSH_INDEX_VERSION}"
            )));
        }
        if bv != sv {
            return Err(LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} {BANDS_FILENAME} version {bv} does not match {SIGNATURES_FILENAME} version {sv}"
            )));
        }
    }

    if let Some(raw_num_docs) = bands_schema.metadata.get(NUM_DOCS_META_KEY) {
        let recorded_docs: usize = raw_num_docs.parse().map_err(|err| {
            LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} has invalid {NUM_DOCS_META_KEY} '{raw_num_docs}': {err}"
            ))
        })?;
        if recorded_docs != signatures_reader.num_rows() {
            return Err(LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} {BANDS_FILENAME} records {recorded_docs} docs, but {SIGNATURES_FILENAME} has {} rows",
                signatures_reader.num_rows()
            )));
        }
    }

    Ok(())
}

/// Parses an optional `u32` schema metadata value, failing closed on malformed text.
fn parse_optional_u32_meta(
    metadata: &HashMap<String, String>,
    key: &str,
    seg_uuid: Uuid,
) -> Result<Option<u32>> {
    let Some(raw) = metadata.get(key) else {
        return Ok(None);
    };
    let parsed = raw.parse::<u32>().map_err(|err| {
        LanceDedupError::invalid_index_format(format!(
            "segment {seg_uuid} has invalid metadata '{key}'='{raw}': {err}"
        ))
    })?;
    Ok(Some(parsed))
}

/// Sequentially projects only `_rowaddr` from `signatures.lance` in bounded batches, appending
/// row addresses into `doc_row_addrs`. When `frag_live_map` is `None`, skips all per-row liveness
/// checks in favor of the zero-cost `AllLive` fast path.
async fn read_segment_row_addrs(
    seg_uuid: Uuid,
    signatures_reader: &dyn IndexReader,
    seg_num_docs: usize,
    frag_live_map: Option<&HashMap<u32, FragmentLiveState>>,
    doc_row_addrs: &mut Vec<u64>,
    live_mask: &mut LiveRowMask,
) -> Result<()> {
    let projection: &[&str] = &[ROW_ADDR];
    let mut start = 0;

    while start < seg_num_docs {
        let end = (start + ROW_ADDR_BATCH_ROWS).min(seg_num_docs);
        let batch = signatures_reader
            .read_range(start..end, Some(projection))
            .await?;

        let col = batch.column_by_name(ROW_ADDR).ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} {SIGNATURES_FILENAME} batch missing '{ROW_ADDR}'"
            ))
        })?;

        let row_addrs = col.as_primitive_opt::<UInt64Type>().ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} {SIGNATURES_FILENAME} '{ROW_ADDR}' column must be UInt64"
            ))
        })?;

        if row_addrs.null_count() > 0 {
            return Err(LanceDedupError::invalid_index_format(format!(
                "segment {seg_uuid} {SIGNATURES_FILENAME} contains null '{ROW_ADDR}' entries"
            )));
        }

        if let Some(live_map) = frag_live_map {
            for &raw_addr in row_addrs.values().iter() {
                let addr = RowAddress::from(raw_addr);
                let is_live = live_map
                    .get(&addr.fragment_id())
                    .is_some_and(|state| state.is_live(addr.row_offset()));
                doc_row_addrs.push(raw_addr);
                live_mask.push(is_live);
            }
        } else {
            doc_row_addrs.extend_from_slice(row_addrs.values().as_ref());
        }

        start = end;
    }

    Ok(())
}
