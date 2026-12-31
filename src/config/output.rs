//! Output column schema, boolean polarity, conflict protection, and emission options.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{LanceDedupError, Result};

/// Default name of the primary boolean output column when using [`EmitPolarity::Selected`].
pub const DEFAULT_SELECTED_COLUMN: &str = "selected";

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

/// Strategy applied when any target output column already exists in the Lance dataset schema.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnConflictPolicy {
    /// Fail closed with [`LanceDedupError::OutputColumnExists`] to prevent accidental overwrite.
    #[default]
    Fail,
    /// Overwrite existing output columns in place via Lance column update.
    Overwrite,
}

/// Configuration controlling how deduplication decisions are emitted back onto a Lance dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputColumnConfig {
    /// Name of the primary boolean decision column (for example, `"selected"` or
    /// `"dedup_is_duplicate"`).
    pub column_name: String,
    /// Boolean polarity for [`Self::column_name`].
    pub polarity: EmitPolarity,
    /// Optional `u64` audit column storing each row's cluster representative identifier.
    pub cluster_id_column: Option<String>,
    /// Optional nullable `u64` audit column storing the winning representative identifier for
    /// duplicate rows (`NULL` for surviving representatives and singletons).
    pub duplicate_of_column: Option<String>,
    /// Optional existing boolean column monotonically narrowed in place (`hygiene_pass &= selected`).
    pub hygiene_pass_column: Option<String>,
    /// Behavior when any emitted column name already exists on the dataset.
    pub conflict_policy: ColumnConflictPolicy,
    /// Optional Lance branch name to create and write into for isolated verification before promote.
    pub branch: Option<String>,
    /// Whether to automatically create a `BITMAP` scalar index on [`Self::column_name`].
    pub create_bitmap_index: bool,
    /// Optional destination URI for materializing a zero-copy row-selection view
    /// `(fragment_id, row_offsets, row_count)` plus an immutable JSON receipt.
    pub selection_view_uri: Option<String>,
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
            hygiene_pass_column: None,
            conflict_policy: ColumnConflictPolicy::Fail,
            branch: None,
            create_bitmap_index: false,
            selection_view_uri: None,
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

    /// Enables emitting a `u64` cluster identifier audit column.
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

    /// Enables monotonic narrowing of an existing boolean hygiene-pass column
    /// (`hygiene_pass &= selected`).
    #[inline]
    pub fn with_hygiene_pass_column(mut self, column: impl Into<String>) -> Self {
        self.hygiene_pass_column = Some(column.into());
        self
    }

    /// Sets the conflict policy when target output columns already exist.
    #[inline]
    pub fn with_conflict_policy(mut self, policy: ColumnConflictPolicy) -> Self {
        self.conflict_policy = policy;
        self
    }

    /// Routes column emission to a dedicated Lance branch.
    #[inline]
    pub fn with_branch(mut self, branch: impl Into<String>) -> Self {
        self.branch = Some(branch.into());
        self
    }

    /// Toggles automatic creation of a `BITMAP` scalar index on [`Self::column_name`].
    #[inline]
    pub fn with_bitmap_index(mut self, create_bitmap_index: bool) -> Self {
        self.create_bitmap_index = create_bitmap_index;
        self
    }

    /// Enables writing an accompanying zero-copy row-selection view and JSON receipt at `uri`.
    #[inline]
    pub fn with_selection_view_uri(mut self, uri: impl Into<String>) -> Self {
        self.selection_view_uri = Some(uri.into());
        self
    }

    /// Returns all newly emitted column names (`column_name` plus configured audit columns).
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

    /// Returns all dataset columns written or updated by this configuration, including
    /// [`Self::hygiene_pass_column`] when configured.
    pub fn all_target_columns(&self) -> Vec<&str> {
        let mut cols = self.emitted_columns();
        if let Some(ref col) = self.hygiene_pass_column {
            cols.push(col.as_str());
        }
        cols
    }

    /// Validates all output column names, uniqueness, and emission parameters (fail-closed).
    pub fn validate(&self) -> Result<()> {
        validate_column_name("output.column_name", &self.column_name)?;

        if let Some(ref col) = self.cluster_id_column {
            validate_column_name("output.cluster_id_column", col)?;
        }
        if let Some(ref col) = self.duplicate_of_column {
            validate_column_name("output.duplicate_of_column", col)?;
        }
        if let Some(ref col) = self.hygiene_pass_column {
            validate_column_name("output.hygiene_pass_column", col)?;
        }

        let mut seen = HashSet::with_capacity(4);
        for col in self.all_target_columns() {
            if !seen.insert(col) {
                return Err(LanceDedupError::invalid_config(format!(
                    "duplicate output target column name '{col}'"
                )));
            }
        }

        if self.branch.as_deref().is_some_and(|b| b.trim().is_empty()) {
            return Err(LanceDedupError::invalid_config(
                "output.branch must not be empty when set",
            ));
        }

        if self
            .selection_view_uri
            .as_deref()
            .is_some_and(|u| u.trim().is_empty())
        {
            return Err(LanceDedupError::invalid_config(
                "output.selection_view_uri must not be empty when set",
            ));
        }

        Ok(())
    }
}

/// Validates a user-configured column name against empty/whitespace strings and reserved Lance
/// virtual system columns.
pub(crate) fn validate_column_name(field_label: &str, name: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(LanceDedupError::invalid_config(format!(
            "{field_label} must not be empty"
        )));
    }
    if is_reserved_lance_system_column(name) {
        return Err(LanceDedupError::invalid_config(format!(
            "{field_label} cannot target reserved Lance system column '{name}'"
        )));
    }
    Ok(())
}

/// Returns `true` if `name` is a reserved Lance virtual/system column.
fn is_reserved_lance_system_column(name: &str) -> bool {
    matches!(
        name,
        "_rowid"
            | "_rowaddr"
            | "_rowoffset"
            | "_row_created_at_version"
            | "_row_last_updated_at_version"
            | "_distance"
    )
}

#[cfg(test)]
mod tests {
    use super::{ColumnConflictPolicy, EmitPolarity, OutputColumnConfig, DEFAULT_SELECTED_COLUMN};

    #[test]
    fn emit_polarity_maps_survival_decisions_accurately() {
        assert!(EmitPolarity::Selected.emit_value(true));
        assert!(!EmitPolarity::Selected.emit_value(false));
        assert!(!EmitPolarity::IsDuplicate.emit_value(true));
        assert!(EmitPolarity::IsDuplicate.emit_value(false));
    }

    #[test]
    fn default_and_audit_output_configs_validate_and_roundtrip_json() {
        let default_cfg = OutputColumnConfig::default();
        assert_eq!(default_cfg.column_name, DEFAULT_SELECTED_COLUMN);
        assert_eq!(default_cfg.polarity, EmitPolarity::Selected);
        assert_eq!(default_cfg.conflict_policy, ColumnConflictPolicy::Fail);
        assert_eq!(default_cfg.emitted_columns(), vec!["selected"]);
        default_cfg.validate().expect("default output config valid");

        let full_cfg = OutputColumnConfig::is_duplicate("dedup_is_duplicate")
            .with_cluster_id_column("dedup_cluster_id")
            .with_duplicate_of_column("duplicate_of")
            .with_hygiene_pass_column("hygiene_pass")
            .with_conflict_policy(ColumnConflictPolicy::Overwrite)
            .with_branch("dedup-run-01")
            .with_bitmap_index(true)
            .with_selection_view_uri("/tmp/selection_view.lance");

        full_cfg.validate().expect("full output config valid");
        assert_eq!(
            full_cfg.emitted_columns(),
            vec!["dedup_is_duplicate", "dedup_cluster_id", "duplicate_of"]
        );
        assert_eq!(
            full_cfg.all_target_columns(),
            vec![
                "dedup_is_duplicate",
                "dedup_cluster_id",
                "duplicate_of",
                "hygiene_pass"
            ]
        );

        let json = serde_json::to_string(&full_cfg).expect("serialize OutputColumnConfig");
        let decoded: OutputColumnConfig =
            serde_json::from_str(&json).expect("deserialize OutputColumnConfig");
        assert_eq!(decoded, full_cfg);
    }

    #[test]
    fn output_config_rejects_empty_reserved_and_colliding_columns() {
        assert!(OutputColumnConfig::selected("").validate().is_err());
        assert!(OutputColumnConfig::selected("   ").validate().is_err());
        assert!(OutputColumnConfig::selected("_rowaddr").validate().is_err());
        assert!(OutputColumnConfig::selected("_rowid").validate().is_err());

        assert!(OutputColumnConfig::selected("selected")
            .with_cluster_id_column("")
            .validate()
            .is_err());
        assert!(OutputColumnConfig::selected("selected")
            .with_duplicate_of_column("_rowaddr")
            .validate()
            .is_err());
        assert!(OutputColumnConfig::selected("selected")
            .with_hygiene_pass_column("  ")
            .validate()
            .is_err());

        // Pairwise collisions among output target columns must fail closed.
        assert!(OutputColumnConfig::selected("selected")
            .with_cluster_id_column("selected")
            .validate()
            .is_err());
        assert!(OutputColumnConfig::selected("selected")
            .with_cluster_id_column("cid")
            .with_duplicate_of_column("cid")
            .validate()
            .is_err());
        assert!(OutputColumnConfig::selected("selected")
            .with_hygiene_pass_column("selected")
            .validate()
            .is_err());

        // Blank branch or selection-view URI must fail closed.
        assert!(OutputColumnConfig::selected("selected")
            .with_branch("   ")
            .validate()
            .is_err());
        assert!(OutputColumnConfig::selected("selected")
            .with_selection_view_uri("")
            .validate()
            .is_err());
    }
}
