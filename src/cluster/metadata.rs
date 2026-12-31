//! Lazy minimal main-table metadata projection for multi-document cluster winner election.

use std::collections::{BTreeMap, HashMap};

use corpus_dedup_core::{BuiltInPolicy, DocId, DocMeta};
use lance::deps::arrow_array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
    StringArray, StringViewArray, UInt32Array, UInt64Array,
};
use lance::deps::arrow_schema::DataType;
use lance::Dataset;
use lance_core::utils::address::RowAddress;

use crate::config::WinnerConfig;
use crate::error::{LanceDedupError, Result};
use crate::index::LocatedMinHashIndex;

/// Maximum rows fetched per `FileFragment::take` call to bound transient memory.
const TAKE_BATCH_ROWS: usize = 16_384;

/// Describes the minimal subset of main-table columns that must be projected for candidate
/// documents belonging to multi-document connected components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectionSpec<'a> {
    /// Optional scalar quality score column.
    pub quality_column: Option<&'a str>,
    /// Optional precomputed document byte-length column.
    pub text_len_column: Option<&'a str>,
    /// Optional text column projected only when `LongestDoc` has no precomputed length column.
    pub text_column_for_len: Option<&'a str>,
}

impl<'a> ProjectionSpec<'a> {
    /// Derives the minimal projection specification needed for `winner` over `text_column`.
    ///
    /// - `BuiltInPolicy::LowestId` with no extra columns configured performs zero main-table reads.
    /// - `BuiltInPolicy::HighestQuality` projects only `winner.quality_column`.
    /// - `BuiltInPolicy::LongestDoc` projects only `winner.text_len_column`, or falls back to
    ///   `text_column` for candidate rows when no precomputed length column is configured.
    pub fn from_winner_config(winner: &'a WinnerConfig, text_column: &'a str) -> Result<Self> {
        winner.validate()?;
        let text_column_for_len =
            if winner.policy == BuiltInPolicy::LongestDoc && winner.text_len_column.is_none() {
                Some(text_column)
            } else {
                None
            };
        Ok(Self {
            quality_column: winner.quality_column.as_deref(),
            text_len_column: winner.text_len_column.as_deref(),
            text_column_for_len,
        })
    }

    /// Returns `true` if no main-table columns need to be read at all (zero-I/O fast path).
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.quality_column.is_none()
            && self.text_len_column.is_none()
            && self.text_column_for_len.is_none()
    }

    /// Collects the deduplicated list of physical column names to project.
    fn column_names(&self) -> Vec<&'a str> {
        let mut cols = Vec::with_capacity(3);
        for col in [
            self.quality_column,
            self.text_len_column,
            self.text_column_for_len,
        ]
        .into_iter()
        .flatten()
        {
            if !cols.contains(&col) {
                cols.push(col);
            }
        }
        cols
    }
}

/// Lazily projects only the metadata columns required by `spec` for `candidate_docs`
/// (typically only members of multi-document connected components), returning a map from
/// `global_doc_idx` to validated [`DocMeta`] keyed by physical `_rowaddr` (`DocId(row_addr)`).
///
/// When `spec.is_empty()` (such as `BuiltInPolicy::LowestId`), performs zero main-table reads.
pub async fn project_candidate_metadata(
    dataset: &Dataset,
    located: &LocatedMinHashIndex,
    spec: &ProjectionSpec<'_>,
    candidate_docs: &[u32],
) -> Result<HashMap<u32, DocMeta>> {
    let mut metas = HashMap::with_capacity(candidate_docs.len());
    if candidate_docs.is_empty() {
        return Ok(metas);
    }

    // Zero-I/O fast path: synthesize DocMeta directly from dense `_rowaddr` mapping.
    if spec.is_empty() {
        for &global_idx in candidate_docs {
            let row_addr = located.row_addr(global_idx).ok_or_else(|| {
                LanceDedupError::invalid_index_format(format!(
                    "global_doc_idx {global_idx} out of bounds for {} indexed docs",
                    located.total_indexed_docs()
                ))
            })?;
            metas.insert(global_idx, DocMeta::new(DocId(row_addr), 0));
        }
        return Ok(metas);
    }

    let proj_cols = spec.column_names();
    for &col in &proj_cols {
        if dataset.schema().field(col).is_none() {
            return Err(LanceDedupError::MissingColumn {
                column: col.to_string(),
            });
        }
    }
    let projection = dataset.schema().project(&proj_cols)?;

    // Group candidate docs by fragment_id and sort by physical row_offset for sequential I/O.
    let mut by_fragment: BTreeMap<u32, Vec<(u32, u32, u64)>> = BTreeMap::new();
    for &global_idx in candidate_docs {
        let row_addr = located.row_addr(global_idx).ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "global_doc_idx {global_idx} out of bounds for {} indexed docs",
                located.total_indexed_docs()
            ))
        })?;
        let addr = RowAddress::from(row_addr);
        by_fragment.entry(addr.fragment_id()).or_default().push((
            addr.row_offset(),
            global_idx,
            row_addr,
        ));
    }

    for (frag_id, mut entries) in by_fragment {
        entries.sort_unstable();
        entries.dedup();

        let fragment = dataset.get_fragment(frag_id as usize).ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "fragment {frag_id} referenced by live indexed row does not exist in dataset"
            ))
        })?;

        for chunk in entries.chunks(TAKE_BATCH_ROWS) {
            let offsets: Vec<u32> = chunk.iter().map(|&(offset, _, _)| offset).collect();
            let batch = fragment.take(&offsets, &projection).await?;
            if batch.num_rows() != chunk.len() {
                return Err(LanceDedupError::invalid_index_format(format!(
                    "fragment {frag_id} take returned {} rows, expected {}",
                    batch.num_rows(),
                    chunk.len()
                )));
            }

            let quality_col = spec
                .quality_column
                .map(|name| require_column(&batch, name))
                .transpose()?;
            let len_col = spec
                .text_len_column
                .map(|name| require_column(&batch, name))
                .transpose()?;
            let text_col = spec
                .text_column_for_len
                .map(|name| require_column(&batch, name))
                .transpose()?;

            for (row_idx, &(_, global_idx, row_addr)) in chunk.iter().enumerate() {
                let byte_len = if let Some(col) = len_col {
                    extract_length_value(col, row_idx, spec.text_len_column.unwrap_or_default())?
                } else if let Some(col) = text_col {
                    extract_text_byte_len(
                        col,
                        row_idx,
                        spec.text_column_for_len.unwrap_or_default(),
                    )?
                } else {
                    0
                };

                let mut meta = DocMeta::new(DocId(row_addr), byte_len);
                if let Some(col) = quality_col {
                    let q_name = spec.quality_column.unwrap_or_default();
                    if let Some(score) = extract_quality_score(col, row_idx, q_name)? {
                        meta = meta.with_quality_score(score);
                    }
                }
                meta.validate()?;
                metas.insert(global_idx, meta);
            }
        }
    }

    Ok(metas)
}

fn require_column<'a>(
    batch: &'a lance::deps::arrow_array::RecordBatch,
    name: &str,
) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| LanceDedupError::MissingColumn {
            column: name.to_string(),
        })
}

fn extract_quality_score(col: &ArrayRef, row: usize, col_name: &str) -> Result<Option<f32>> {
    if col.is_null(row) {
        return Ok(None);
    }
    let val = match col.data_type() {
        DataType::Float32 => col
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("Float32Array")
            .value(row),
        DataType::Float64 => col
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64Array")
            .value(row) as f32,
        DataType::Int32 => col
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("Int32Array")
            .value(row) as f32,
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64Array")
            .value(row) as f32,
        DataType::UInt32 => col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("UInt32Array")
            .value(row) as f32,
        DataType::UInt64 => col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("UInt64Array")
            .value(row) as f32,
        other => {
            return Err(LanceDedupError::invalid_config(format!(
                "quality column '{col_name}' has unsupported data type {other:?}"
            )));
        }
    };
    Ok(Some(val))
}

fn extract_length_value(col: &ArrayRef, row: usize, col_name: &str) -> Result<usize> {
    if col.is_null(row) {
        return Ok(0);
    }
    let raw: i128 = match col.data_type() {
        DataType::UInt64 => i128::from(
            col.as_any()
                .downcast_ref::<UInt64Array>()
                .expect("UInt64Array")
                .value(row),
        ),
        DataType::UInt32 => i128::from(
            col.as_any()
                .downcast_ref::<UInt32Array>()
                .expect("UInt32Array")
                .value(row),
        ),
        DataType::Int64 => i128::from(
            col.as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64Array")
                .value(row),
        ),
        DataType::Int32 => i128::from(
            col.as_any()
                .downcast_ref::<Int32Array>()
                .expect("Int32Array")
                .value(row),
        ),
        other => {
            return Err(LanceDedupError::invalid_config(format!(
                "text_len column '{col_name}' has unsupported data type {other:?}"
            )));
        }
    };

    usize::try_from(raw).map_err(|_| {
        LanceDedupError::invalid_config(format!(
            "text_len column '{col_name}' contains invalid length value {raw}"
        ))
    })
}

fn extract_text_byte_len(col: &ArrayRef, row: usize, col_name: &str) -> Result<usize> {
    if col.is_null(row) {
        return Ok(0);
    }
    let len = match col.data_type() {
        DataType::Utf8 => col
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("StringArray")
            .value(row)
            .len(),
        DataType::LargeUtf8 => col
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("LargeStringArray")
            .value(row)
            .len(),
        DataType::Utf8View => col
            .as_any()
            .downcast_ref::<StringViewArray>()
            .expect("StringViewArray")
            .value(row)
            .len(),
        other => {
            return Err(LanceDedupError::invalid_config(format!(
                "text column '{col_name}' has unsupported string data type {other:?}"
            )));
        }
    };
    Ok(len)
}
