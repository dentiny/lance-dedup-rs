//! Read-only streaming Arrow `RecordBatch` output aligned with live dataset `_rowaddr`s.

pub mod batch_reader;

pub use batch_reader::{build_decision_batch_reader, DecisionBatchReader};
