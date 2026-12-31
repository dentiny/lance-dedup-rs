//! Zero-copy row-selection view `(fragment_id, row_offsets, row_count)` materialization and
//! immutable JSON receipt emission.

use std::sync::Arc;

use corpus_dedup_core::DedupDecision;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::builder::{ListBuilder, UInt32Builder};
use lance::deps::arrow_array::{
    ArrayRef, RecordBatch, RecordBatchIterator, UInt32Array, UInt64Array,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use serde::{Deserialize, Serialize};

use crate::error::{LanceDedupError, Result};

/// Immutable JSON receipt recording the provenance and summary counts of a materialized
/// zero-copy row-selection view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectionViewReceipt {
    /// URI of the source Lance dataset snapshot.
    pub source_dataset_uri: String,
    /// Exact version of the source Lance dataset snapshot.
    pub source_dataset_version: u64,
    /// Indexed text column deduplicated to produce this selection view.
    pub text_column: String,
    /// Destination URI where the selection-view Lance dataset was written.
    pub selection_view_uri: String,
    /// Total active rows in the source dataset snapshot.
    pub total_live_rows: u64,
    /// Number of surviving rows selected (`is_selected == true`).
    pub selected_rows: u64,
    /// Number of duplicate rows excluded (`is_selected == false`).
    pub duplicate_rows: u64,
    /// Number of active fragments included in the selection view.
    pub fragment_count: usize,
}

/// Output metadata returned by [`write_selection_view`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionViewResult {
    /// URI of the written selection-view Lance dataset.
    pub uri: String,
    /// Local filesystem path of the accompanying JSON receipt, if written to local storage.
    pub receipt_path: Option<String>,
    /// Provenance and count receipt for the selection view.
    pub receipt: SelectionViewReceipt,
}

/// Materializes a zero-copy row-selection view `(fragment_id: UInt32, row_offsets: List<UInt32>,
/// row_count: UInt64)` as a Lance dataset at `view_uri`, plus an immutable JSON receipt file when
/// `view_uri` points to local storage.
///
/// Only surviving physical row offsets are stored — zero source text or payload bytes are copied.
pub async fn write_selection_view(
    source_dataset: &Dataset,
    text_column: &str,
    decisions: &[DedupDecision],
    view_uri: &str,
) -> Result<SelectionViewResult> {
    if view_uri.trim().is_empty() {
        return Err(LanceDedupError::invalid_config(
            "selection_view_uri must not be empty",
        ));
    }

    let sorted_storage;
    let sorted_decisions: &[DedupDecision] = if decisions.is_sorted_by_key(|d| d.doc_id) {
        decisions
    } else {
        let mut cloned = decisions.to_vec();
        cloned.sort_unstable_by_key(|d| d.doc_id);
        sorted_storage = cloned;
        &sorted_storage
    };

    let mut fragments = source_dataset.get_fragments();
    fragments.sort_unstable_by_key(|f| f.id());

    let mut frag_ids = Vec::with_capacity(fragments.len());
    let mut row_counts = Vec::with_capacity(fragments.len());
    let mut offsets_builder = ListBuilder::new(UInt32Builder::new()).with_field(Field::new(
        "item",
        DataType::UInt32,
        false,
    ));

    let mut decision_cursor = 0;
    let mut total_live_rows: u64 = 0;
    let mut selected_rows: u64 = 0;
    let mut duplicate_rows: u64 = 0;

    for fragment in &fragments {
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

        let mut frag_selected: u64 = 0;
        for row_offset in 0..physical_rows {
            if deletion_vector
                .as_ref()
                .is_some_and(|dv| dv.contains(row_offset))
            {
                continue;
            }

            total_live_rows += 1;
            let row_addr = u64::from(RowAddress::new_from_parts(frag_id, row_offset));

            while decision_cursor < sorted_decisions.len()
                && sorted_decisions[decision_cursor].doc_id.as_u64() < row_addr
            {
                decision_cursor += 1;
            }

            let is_selected = if decision_cursor < sorted_decisions.len()
                && sorted_decisions[decision_cursor].doc_id.as_u64() == row_addr
            {
                let d = sorted_decisions[decision_cursor];
                decision_cursor += 1;
                !d.is_duplicate
            } else {
                // Live row omitted from MinHash index (e.g. tokenless text): keep as selected.
                true
            };

            if is_selected {
                offsets_builder.values().append_value(row_offset);
                frag_selected += 1;
                selected_rows += 1;
            } else {
                duplicate_rows += 1;
            }
        }

        offsets_builder.append(true);
        frag_ids.push(frag_id);
        row_counts.push(frag_selected);
    }

    let item_field = Arc::new(Field::new("item", DataType::UInt32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("fragment_id", DataType::UInt32, false),
        Field::new("row_offsets", DataType::List(item_field), false),
        Field::new("row_count", DataType::UInt64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt32Array::from(frag_ids)) as ArrayRef,
            Arc::new(offsets_builder.finish()) as ArrayRef,
            Arc::new(UInt64Array::from(row_counts)) as ArrayRef,
        ],
    )
    .map_err(|err| LanceDedupError::invalid_index_format(format!("selection view batch: {err}")))?;

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let write_params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    Dataset::write(reader, view_uri, Some(write_params)).await?;

    let receipt = SelectionViewReceipt {
        source_dataset_uri: source_dataset.uri().to_string(),
        source_dataset_version: source_dataset.version().version,
        text_column: text_column.to_string(),
        selection_view_uri: view_uri.to_string(),
        total_live_rows,
        selected_rows,
        duplicate_rows,
        fragment_count: fragments.len(),
    };

    let receipt_path = if !view_uri.contains("://") {
        let path = format!("{view_uri}.receipt.json");
        let payload = serde_json::to_string_pretty(&receipt)?;
        std::fs::write(&path, payload)?;
        Some(path)
    } else {
        None
    };

    Ok(SelectionViewResult {
        uri: view_uri.to_string(),
        receipt_path,
        receipt,
    })
}
