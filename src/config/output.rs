//! Arrow `RecordBatch` output schema, column naming, boolean polarity, and batching options.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::config::validation::validate_column_name;
use crate::error::{LanceDedupError, Result};

/// Default name of the primary boolean output column when using [`EmitPolarity::Selected`].
pub const DEFAULT_SELECTED_COLUMN: &str = "selected";

/// Default number of rows emitted per Arrow `RecordBatch`.
pub const DEFAULT_OUTPUT_BATCH_ROWS: usize = 65_536;

/// Boolean semantics written to the primary deduplication output column.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmitPolarity {
    /// `true` marks surviving unique/representative rows; `false` marks dropped duplicates.
    #[default]
    Selected,
    /// `true` marks dropped duplicates; `false` marks surviving unique/representative rows.
    IsDuplicate,
}

impl EmitPolarity {
    /// Translates a survival decision (`is_selected`) into the boolean value emitted under this
    /// polarity.
    #[inline]
    pub const fn emit_value(self, is_selected: bool) -> bool {
        match self {
            Self::Selected => is_selected,
            Self::IsDuplicate => !is_selected,
        }
    }
}

/// Configuration describing the Arrow `RecordBatch` schema and batching emitted by
/// [`crate::output::DecisionBatchReader`].
///
/// The emitted batches are always anchored by a non-null `_rowaddr: UInt64` column so callers can
/// directly feed the stream into `Dataset::merge(..., "_rowaddr", "_rowaddr")`, DataFusion, or
/// custom pipelines without this library mutating the source dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputColumnConfig {
    /// Name of the primary non-null boolean decision column (for example, `"selected"` or
    /// `"dedup_is_duplicate"`).
    pub column_name: String,
    /// Boolean polarity for [`Self::column_name`].
    pub polarity: EmitPolarity,
    /// Optional non-null `u64` audit column storing each row's cluster representative `_rowaddr`.
    pub cluster_id_column: Option<String>,
    /// Optional nullable `u64` audit column storing the winning representative `_rowaddr` for
    /// duplicate rows (`NULL` for surviving representatives and singletons).
    pub duplicate_of_column: Option<String>,
    /// Maximum number of rows per emitted Arrow `RecordBatch`.
    pub batch_size: usize,
}

impl Default for OutputColumnConfig {
    fn default() -> Self {
        Self::selected(DEFAULT_SELECTED_COLUMN)
    }
}

impl OutputColumnConfig {
    /// Creates an output configuration emitting a single survival-flag column
    /// (`true` = keep, `false` = duplicate).
    #[inline]
    pub fn selected(column_name: impl Into<String>) -> Self {
        Self {
            column_name: column_name.into(),
            polarity: EmitPolarity::Selected,
            cluster_id_column: None,
            duplicate_of_column: None,
            batch_size: DEFAULT_OUTPUT_BATCH_ROWS,
        }
    }

    /// Creates an output configuration emitting a single duplicate-flag column
    /// (`true` = duplicate, `false` = keep).
    #[inline]
    pub fn is_duplicate(column_name: impl Into<String>) -> Self {
        Self {
            polarity: EmitPolarity::IsDuplicate,
            ..Self::selected(column_name)
        }
    }

    /// Enables emitting a non-null `u64` cluster identifier audit column.
    #[inline]
    pub fn with_cluster_id_column(mut self, column: impl Into<String>) -> Self {
        self.cluster_id_column = Some(column.into());
        self
    }

    /// Enables emitting a nullable `u64` `duplicate_of` audit column.
    #[inline]
    pub fn with_duplicate_of_column(mut self, column: impl Into<String>) -> Self {
        self.duplicate_of_column = Some(column.into());
        self
    }

    /// Sets the maximum number of rows emitted per Arrow `RecordBatch`.
    #[inline]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Returns all user-named output columns (`column_name` plus configured audit columns),
    /// excluding the fixed `_rowaddr` anchor column.
    pub fn emitted_columns(&self) -> Vec<&str> {
        let mut cols = Vec::with_capacity(3);
        cols.push(self.column_name.as_str());
        if let Some(ref col) = self.cluster_id_column {
            cols.push(col.as_str());
        }
        if let Some(ref col) = self.duplicate_of_column {
            cols.push(col.as_str());
        }
        cols
    }

    /// Validates all output column names, uniqueness, and batch size (fail-closed).
    pub fn validate(&self) -> Result<()> {
        validate_column_name("output.column_name", &self.column_name)?;

        if let Some(ref col) = self.cluster_id_column {
            validate_column_name("output.cluster_id_column", col)?;
        }
        if let Some(ref col) = self.duplicate_of_column {
            validate_column_name("output.duplicate_of_column", col)?;
        }

        let mut seen = HashSet::with_capacity(3);
        for col in self.emitted_columns() {
            if !seen.insert(col) {
                return Err(LanceDedupError::invalid_config(format!(
                    "duplicate output column name '{col}'"
                )));
            }
        }

        if self.batch_size == 0 {
            return Err(LanceDedupError::invalid_config(
                "output.batch_size must be > 0",
            ));
        }

        Ok(())
    }
}
