//! Non-destructive `_rowaddr`-aligned Arrow `RecordBatch` streaming and Lance column emission,
//! with optional branch isolation, conflict protection, `BITMAP` scalar indexing, and zero-copy
//! selection-view materialization.

use std::sync::Arc;

use corpus_dedup_core::DedupDecision;
use lance::deps::arrow_array::{
    Array, ArrayRef, BooleanArray, RecordBatch, RecordBatchReader, UInt64Array,
};
use lance::deps::arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_core::ROW_ADDR;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;

use crate::config::{ColumnConflictPolicy, OutputColumnConfig};
use crate::error::{LanceDedupError, Result};
use crate::writer::selection_view::{write_selection_view, SelectionViewResult};

/// Default batch size emitted by [`DecisionBatchReader`].
pub const DEFAULT_EMIT_BATCH_ROWS: usize = 65_536;

/// Maximum rows fetched per `FileFragment::take` call when reading an existing hygiene column.
const HYGIENE_TAKE_BATCH_ROWS: usize = 16_384;

/// Compact representation of live physical row offsets within one Lance fragment.
///
/// Fragments without a deletion vector require zero heap allocation (`Dense`).
#[derive(Debug, Clone)]
enum LiveFragmentRows {
    /// All physical offsets `0..physical_rows` are live (zero allocation).
    Dense {
        fragment_id: u32,
        physical_rows: u32,
    },
    /// Explicit sorted list of live physical offsets for a fragment with a deletion vector.
    Filtered {
        fragment_id: u32,
        live_offsets: Vec<u32>,
    },
}

impl LiveFragmentRows {
    #[inline]
    fn fragment_id(&self) -> u32 {
        match *self {
            Self::Dense { fragment_id, .. } | Self::Filtered { fragment_id, .. } => fragment_id,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Dense { physical_rows, .. } => *physical_rows as usize,
            Self::Filtered { live_offsets, .. } => live_offsets.len(),
        }
    }

    #[inline]
    fn offset_at(&self, pos: usize) -> u32 {
        match self {
            Self::Dense { .. } => pos as u32,
            Self::Filtered { live_offsets, .. } => live_offsets[pos],
        }
    }
}

/// Summary counts and provenance returned by [`emit_dedup_columns`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmitResult {
    /// Dataset version committed after emitting columns (and optional BITMAP index).
    pub dataset_version: u64,
    /// Branch name written to when branch isolation was configured (`None` for in-place write).
    pub branch: Option<String>,
    /// Total live rows aligned and emitted across all active fragments.
    pub total_live_rows: u64,
    /// Number of surviving rows (`is_selected == true`).
    pub selected_rows: u64,
    /// Number of duplicate rows (`is_selected == false`).
    pub duplicate_rows: u64,
    /// Columns written or updated on the target dataset.
    pub written_columns: Vec<String>,
    /// Whether a `BITMAP` scalar index was created on the primary boolean column.
    pub bitmap_index_created: bool,
    /// Accompanying zero-copy selection view output when `selection_view_uri` was configured.
    pub selection_view: Option<SelectionViewResult>,
}

/// Streaming Arrow [`RecordBatchReader`] emitting `_rowaddr`-aligned deduplication decision
/// batches for every live row of a Lance dataset without touching text payloads.
///
/// Can be consumed directly by downstream Arrow/DataFusion pipelines or fed straight into
/// [`Dataset::merge`] for non-destructive column evolution.
pub struct DecisionBatchReader {
    schema: SchemaRef,
    live_fragments: Vec<LiveFragmentRows>,
    decisions: Vec<DedupDecision>,
    decision_cursor: usize,
    hygiene_values: Option<Vec<Option<bool>>>,
    hygiene_cursor: usize,
    output: OutputColumnConfig,
    batch_size: usize,
    frag_idx: usize,
    frag_pos: usize,
}

impl DecisionBatchReader {
    /// Builds the Arrow output schema implied by `output` (always anchored by `_rowaddr: UInt64`).
    pub fn output_schema(output: &OutputColumnConfig) -> SchemaRef {
        let mut fields = Vec::with_capacity(5);
        fields.push(Field::new(ROW_ADDR, DataType::UInt64, false));
        fields.push(Field::new(&output.column_name, DataType::Boolean, false));
        if let Some(ref col) = output.cluster_id_column {
            fields.push(Field::new(col, DataType::UInt64, false));
        }
        if let Some(ref col) = output.duplicate_of_column {
            fields.push(Field::new(col, DataType::UInt64, true));
        }
        if let Some(ref col) = output.hygiene_pass_column {
            fields.push(Field::new(col, DataType::Boolean, true));
        }
        Arc::new(Schema::new(fields))
    }

    fn next_batch_inner(&mut self) -> std::result::Result<Option<RecordBatch>, ArrowError> {
        while self.frag_idx < self.live_fragments.len()
            && self.frag_pos >= self.live_fragments[self.frag_idx].len()
        {
            self.frag_idx += 1;
            self.frag_pos = 0;
        }
        if self.frag_idx >= self.live_fragments.len() {
            return Ok(None);
        }

        let mut row_addrs = Vec::with_capacity(self.batch_size);
        let mut primary_flags = Vec::with_capacity(self.batch_size);
        let mut cluster_ids = self
            .output
            .cluster_id_column
            .as_ref()
            .map(|_| Vec::with_capacity(self.batch_size));
        let mut duplicate_ofs = self
            .output
            .duplicate_of_column
            .as_ref()
            .map(|_| Vec::with_capacity(self.batch_size));
        let mut hygiene_out = self
            .output
            .hygiene_pass_column
            .as_ref()
            .map(|_| Vec::with_capacity(self.batch_size));

        while row_addrs.len() < self.batch_size && self.frag_idx < self.live_fragments.len() {
            let frag = &self.live_fragments[self.frag_idx];
            if self.frag_pos >= frag.len() {
                self.frag_idx += 1;
                self.frag_pos = 0;
                continue;
            }

            let row_offset = frag.offset_at(self.frag_pos);
            self.frag_pos += 1;

            let row_addr = u64::from(RowAddress::new_from_parts(frag.fragment_id(), row_offset));
            while self.decision_cursor < self.decisions.len()
                && self.decisions[self.decision_cursor].doc_id.as_u64() < row_addr
            {
                self.decision_cursor += 1;
            }

            let (is_selected, cluster_id, duplicate_of) = if self.decision_cursor
                < self.decisions.len()
                && self.decisions[self.decision_cursor].doc_id.as_u64() == row_addr
            {
                let d = self.decisions[self.decision_cursor];
                self.decision_cursor += 1;
                (
                    !d.is_duplicate,
                    d.cluster_id,
                    d.duplicate_of.map(|id| id.as_u64()),
                )
            } else {
                // Live row omitted from MinHash index (e.g. tokenless text): singleton selected.
                (true, row_addr, None)
            };

            row_addrs.push(row_addr);
            primary_flags.push(self.output.polarity.emit_value(is_selected));
            if let Some(ref mut cids) = cluster_ids {
                cids.push(cluster_id);
            }
            if let Some(ref mut dups) = duplicate_ofs {
                dups.push(duplicate_of);
            }
            if let Some(ref mut hout) = hygiene_out {
                let prev = self
                    .hygiene_values
                    .as_ref()
                    .and_then(|vals| vals.get(self.hygiene_cursor).copied())
                    .flatten();
                self.hygiene_cursor += 1;
                hout.push(prev.map(|p| p && is_selected));
            }
        }

        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.schema.fields().len());
        columns.push(Arc::new(UInt64Array::from(row_addrs)) as ArrayRef);
        columns.push(Arc::new(BooleanArray::from(primary_flags)) as ArrayRef);
        if let Some(cids) = cluster_ids {
            columns.push(Arc::new(UInt64Array::from(cids)) as ArrayRef);
        }
        if let Some(dups) = duplicate_ofs {
            columns.push(Arc::new(UInt64Array::from(dups)) as ArrayRef);
        }
        if let Some(hout) = hygiene_out {
            columns.push(Arc::new(BooleanArray::from(hout)) as ArrayRef);
        }

        RecordBatch::try_new(self.schema.clone(), columns).map(Some)
    }
}

impl Iterator for DecisionBatchReader {
    type Item = std::result::Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_batch_inner() {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => None,
            Err(err) => Some(Err(err)),
        }
    }
}

impl RecordBatchReader for DecisionBatchReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Builds a streaming [`DecisionBatchReader`] aligned 1:1 with every live row in `dataset`,
/// without mutating the dataset or reading text payloads.
pub async fn build_decision_batch_reader(
    dataset: &Dataset,
    decisions: &[DedupDecision],
    output: &OutputColumnConfig,
    batch_size: usize,
) -> Result<DecisionBatchReader> {
    output.validate()?;
    if batch_size == 0 {
        return Err(LanceDedupError::invalid_config(
            "emit batch_size must be > 0",
        ));
    }

    let live_fragments = collect_live_fragments(dataset).await?;
    let hygiene_values = if let Some(ref hygiene_col) = output.hygiene_pass_column {
        Some(read_hygiene_column(dataset, &live_fragments, hygiene_col).await?)
    } else {
        None
    };

    let mut sorted_decisions = decisions.to_vec();
    if !sorted_decisions.is_sorted_by_key(|d| d.doc_id) {
        sorted_decisions.sort_unstable_by_key(|d| d.doc_id);
    }

    Ok(DecisionBatchReader {
        schema: DecisionBatchReader::output_schema(output),
        live_fragments,
        decisions: sorted_decisions,
        decision_cursor: 0,
        hygiene_values,
        hygiene_cursor: 0,
        output: output.clone(),
        batch_size,
        frag_idx: 0,
        frag_pos: 0,
    })
}

/// Emits deduplication decision columns non-destructively onto `dataset` (or onto an isolated
/// Lance branch when `output.branch` is set), aligned by physical `_rowaddr` without rewriting
/// existing text or payload data files.
///
/// - Enforces [`ColumnConflictPolicy::Fail`] before mutating the dataset.
/// - Supports optional audit columns (`cluster_id_column`, `duplicate_of_column`), monotonic
///   narrowing of `hygiene_pass_column` (`hygiene_pass &= selected`), automatic `BITMAP` scalar
///   indexing, and optional zero-copy selection-view materialization.
pub async fn emit_dedup_columns(
    dataset: &mut Dataset,
    text_column: &str,
    decisions: &[DedupDecision],
    output: &OutputColumnConfig,
) -> Result<EmitResult> {
    output.validate()?;

    if let Some(ref hygiene_col) = output.hygiene_pass_column {
        let Some(field) = dataset.schema().field(hygiene_col) else {
            return Err(LanceDedupError::MissingColumn {
                column: hygiene_col.clone(),
            });
        };
        if field.data_type() != DataType::Boolean {
            return Err(LanceDedupError::invalid_config(format!(
                "hygiene_pass_column '{hygiene_col}' must have Boolean type, got {:?}",
                field.data_type()
            )));
        }
    }

    let existing_emitted: Vec<String> = output
        .emitted_columns()
        .into_iter()
        .filter(|col| dataset.schema().field(col).is_some())
        .map(str::to_string)
        .collect();

    if !existing_emitted.is_empty() && output.conflict_policy == ColumnConflictPolicy::Fail {
        return Err(LanceDedupError::OutputColumnExists {
            column: existing_emitted[0].clone(),
        });
    }

    // Collect live fragments and existing hygiene column from the source snapshot before mutation.
    let live_fragments = collect_live_fragments(dataset).await?;
    let hygiene_values = if let Some(ref hygiene_col) = output.hygiene_pass_column {
        Some(read_hygiene_column(dataset, &live_fragments, hygiene_col).await?)
    } else {
        None
    };

    let mut sorted_decisions = decisions.to_vec();
    if !sorted_decisions.is_sorted_by_key(|d| d.doc_id) {
        sorted_decisions.sort_unstable_by_key(|d| d.doc_id);
    }

    let (total_live_rows, selected_rows, duplicate_rows) =
        summarize_live_counts(&live_fragments, &sorted_decisions);

    let reader = DecisionBatchReader {
        schema: DecisionBatchReader::output_schema(output),
        live_fragments,
        decisions: sorted_decisions.clone(),
        decision_cursor: 0,
        hygiene_values,
        hygiene_cursor: 0,
        output: output.clone(),
        batch_size: DEFAULT_EMIT_BATCH_ROWS,
        frag_idx: 0,
        frag_pos: 0,
    };

    // Route writes to an isolated Lance branch when configured; main stays untouched.
    let mut branch_ds = if let Some(ref branch_name) = output.branch {
        Some(
            dataset
                .create_branch(branch_name, dataset.version().version, None)
                .await?,
        )
    } else {
        None
    };
    let target: &mut Dataset = match branch_ds.as_mut() {
        Some(branch) => branch,
        None => dataset,
    };

    // Metadata-only drop for columns being overwritten or narrowed in place.
    let mut cols_to_drop: Vec<String> = existing_emitted;
    if let Some(ref hygiene_col) = output.hygiene_pass_column {
        cols_to_drop.push(hygiene_col.clone());
    }
    if !cols_to_drop.is_empty() {
        let drop_refs: Vec<&str> = cols_to_drop.iter().map(String::as_str).collect();
        target.drop_columns(&drop_refs).await?;
    }

    // Non-destructive column evolution joined on physical `_rowaddr` (never rewrites text files).
    target.merge(reader, ROW_ADDR, ROW_ADDR).await?;

    if output.create_bitmap_index {
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
        target
            .create_index(
                &[output.column_name.as_str()],
                IndexType::Bitmap,
                None,
                &params,
                true,
            )
            .await?;
    }

    let selection_view = if let Some(ref view_uri) = output.selection_view_uri {
        Some(write_selection_view(target, text_column, &sorted_decisions, view_uri).await?)
    } else {
        None
    };

    let written_columns = output
        .all_target_columns()
        .into_iter()
        .map(str::to_string)
        .collect();

    Ok(EmitResult {
        dataset_version: target.version().version,
        branch: output.branch.clone(),
        total_live_rows,
        selected_rows,
        duplicate_rows,
        written_columns,
        bitmap_index_created: output.create_bitmap_index,
        selection_view,
    })
}

/// Collects live row descriptors for every active fragment sorted by ascending `fragment_id`.
async fn collect_live_fragments(dataset: &Dataset) -> Result<Vec<LiveFragmentRows>> {
    let mut fragments = dataset.get_fragments();
    fragments.sort_unstable_by_key(|f| f.id());

    let mut out = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        let fragment_id = u32::try_from(fragment.id()).map_err(|_| {
            LanceDedupError::invalid_index_format(format!(
                "fragment id {} does not fit in u32",
                fragment.id()
            ))
        })?;
        let physical_rows = u32::try_from(fragment.physical_rows().await?).map_err(|_| {
            LanceDedupError::invalid_index_format(format!(
                "fragment {fragment_id} physical row count does not fit in u32"
            ))
        })?;

        if fragment.metadata().deletion_file.is_some() {
            if let Some(dv) = fragment.get_deletion_vector().await? {
                let mut live_offsets = Vec::with_capacity(physical_rows as usize);
                for offset in 0..physical_rows {
                    if !dv.contains(offset) {
                        live_offsets.push(offset);
                    }
                }
                out.push(LiveFragmentRows::Filtered {
                    fragment_id,
                    live_offsets,
                });
                continue;
            }
        }

        out.push(LiveFragmentRows::Dense {
            fragment_id,
            physical_rows,
        });
    }

    Ok(out)
}

/// Reads an existing boolean `hygiene_pass` column aligned in exact `live_fragments` order.
async fn read_hygiene_column(
    dataset: &Dataset,
    live_fragments: &[LiveFragmentRows],
    column_name: &str,
) -> Result<Vec<Option<bool>>> {
    let projection = dataset.schema().project(&[column_name])?;
    let total_rows: usize = live_fragments.iter().map(LiveFragmentRows::len).sum();
    let mut values = Vec::with_capacity(total_rows);

    for live_frag in live_fragments {
        let frag_id = live_frag.fragment_id();
        let frag_len = live_frag.len();
        if frag_len == 0 {
            continue;
        }
        let fragment = dataset.get_fragment(frag_id as usize).ok_or_else(|| {
            LanceDedupError::invalid_index_format(format!(
                "fragment {frag_id} disappeared while reading '{column_name}'"
            ))
        })?;

        let mut start = 0;
        while start < frag_len {
            let end = (start + HYGIENE_TAKE_BATCH_ROWS).min(frag_len);
            let offsets: Vec<u32> = (start..end).map(|pos| live_frag.offset_at(pos)).collect();
            let batch = fragment.take(&offsets, &projection).await?;
            let col = batch.column_by_name(column_name).ok_or_else(|| {
                LanceDedupError::MissingColumn {
                    column: column_name.to_string(),
                }
            })?;
            let bool_arr = col
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    LanceDedupError::invalid_config(format!(
                        "hygiene_pass_column '{column_name}' must be Boolean"
                    ))
                })?;

            for row in 0..bool_arr.len() {
                if bool_arr.is_null(row) {
                    values.push(None);
                } else {
                    values.push(Some(bool_arr.value(row)));
                }
            }
            start = end;
        }
    }

    Ok(values)
}

/// Computes `(total_live_rows, selected_rows, duplicate_rows)` across all active fragments.
fn summarize_live_counts(
    live_fragments: &[LiveFragmentRows],
    sorted_decisions: &[DedupDecision],
) -> (u64, u64, u64) {
    let total_live_rows: u64 = live_fragments.iter().map(|f| f.len() as u64).sum();
    let duplicate_rows: u64 = sorted_decisions.iter().filter(|d| d.is_duplicate).count() as u64;
    let selected_rows = total_live_rows.saturating_sub(duplicate_rows);
    (total_live_rows, selected_rows, duplicate_rows)
}
