//! Non-destructive Arrow `RecordBatch` emission, Lance column evolution, and branch isolation.

pub mod emitter;

pub use emitter::{
    build_decision_batch_reader, emit_dedup_columns, DecisionBatchReader, EmitResult,
    DEFAULT_EMIT_BATCH_ROWS,
};
