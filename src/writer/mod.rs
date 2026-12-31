//! Non-destructive Arrow `RecordBatch` emission, Lance column evolution, branch isolation,
//! `BITMAP` indexing, and zero-copy selection views.

pub mod emitter;
pub mod selection_view;

pub use emitter::{
    build_decision_batch_reader, emit_dedup_columns, DecisionBatchReader, EmitResult,
    DEFAULT_EMIT_BATCH_ROWS,
};
pub use selection_view::{write_selection_view, SelectionViewReceipt, SelectionViewResult};
