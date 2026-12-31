//! Shared column-name validation helpers for configuration structs.

use crate::error::{LanceDedupError, Result};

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
