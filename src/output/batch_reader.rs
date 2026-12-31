//! Pure read-only streaming Arrow `RecordBatchReader` emitting `_rowaddr`-aligned deduplication
//! decisions for every live row of a Lance dataset.

use std::sync::Arc;

use corpus_dedup_core::DedupDecision;
use lance::deps::arrow_array::{
    ArrayRef, BooleanArray, RecordBatch, RecordBatchReader, UInt64Array,
};
use lance::deps::arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_core::ROW_ADDR;

use crate::config::OutputColumnConfig;
use crate::error::{LanceDedupError, Result};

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

/// Streaming Arrow [`RecordBatchReader`] emitting `_rowaddr`-aligned deduplication decision
/// batches for every live row of a Lance dataset without mutating the dataset or reading text
/// payloads.
///
/// Callers can pass this reader directly to `Dataset::merge(reader, "_rowaddr", "_rowaddr")` on
/// `main` or a branch, feed it into DataFusion, or consume the Arrow `RecordBatch`es in memory.
pub struct DecisionBatchReader {
    schema: SchemaRef,
    live_fragments: Vec<LiveFragmentRows>,
    decisions: Vec<DedupDecision>,
    decision_cursor: usize,
    output: OutputColumnConfig,
    frag_idx: usize,
    frag_pos: usize,
}

impl DecisionBatchReader {
    /// Builds the Arrow output schema implied by `output` (always anchored by `_rowaddr: UInt64`).
    pub fn output_schema(output: &OutputColumnConfig) -> SchemaRef {
        let mut fields = Vec::with_capacity(4);
        fields.push(Field::new(ROW_ADDR, DataType::UInt64, false));
        fields.push(Field::new(&output.column_name, DataType::Boolean, false));
        if let Some(ref col) = output.cluster_id_column {
            fields.push(Field::new(col, DataType::UInt64, false));
        }
        if let Some(ref col) = output.duplicate_of_column {
            fields.push(Field::new(col, DataType::UInt64, true));
        }
        Arc::new(Schema::new(fields))
    }

    /// Total number of live dataset rows that this reader will emit across all batches.
    #[inline]
    pub fn total_live_rows(&self) -> u64 {
        self.live_fragments.iter().map(|f| f.len() as u64).sum()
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

        let batch_size = self.output.batch_size;
        let mut row_addrs = Vec::with_capacity(batch_size);
        let mut primary_flags = Vec::with_capacity(batch_size);
        let mut cluster_ids = self
            .output
            .cluster_id_column
            .as_ref()
            .map(|_| Vec::with_capacity(batch_size));
        let mut duplicate_ofs = self
            .output
            .duplicate_of_column
            .as_ref()
            .map(|_| Vec::with_capacity(batch_size));

        while row_addrs.len() < batch_size && self.frag_idx < self.live_fragments.len() {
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

/// Builds a read-only streaming [`DecisionBatchReader`] aligned 1:1 with every live row in
/// `dataset`, without mutating the dataset or reading text payloads.
pub async fn build_decision_batch_reader(
    dataset: &Dataset,
    decisions: &[DedupDecision],
    output: &OutputColumnConfig,
) -> Result<DecisionBatchReader> {
    output.validate()?;

    let live_fragments = collect_live_fragments(dataset).await?;
    let mut sorted_decisions = decisions.to_vec();
    if !sorted_decisions.is_sorted_by_key(|d| d.doc_id) {
        sorted_decisions.sort_unstable_by_key(|d| d.doc_id);
    }

    Ok(DecisionBatchReader {
        schema: DecisionBatchReader::output_schema(output),
        live_fragments,
        decisions: sorted_decisions,
        decision_cursor: 0,
        output: output.clone(),
        frag_idx: 0,
        frag_pos: 0,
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
