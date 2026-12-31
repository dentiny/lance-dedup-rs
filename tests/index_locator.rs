//! Integration tests for MinHash LSH index discovery, coverage validation, and live-row masking.

use std::sync::Arc;

use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use more_asserts::assert_gt;
use tempfile::tempdir;

use lance_dedup_rs::{locate_minhash_index, IndexConfig, LanceDedupError, PartialCoveragePolicy};

fn sample_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]))
}

fn sample_batch(ids: std::ops::Range<i32>) -> RecordBatch {
    let texts: Vec<String> = ids
        .clone()
        .map(|id| {
            format!(
                "document {id} shares common tokens alpha beta gamma delta epsilon zeta eta theta"
            )
        })
        .collect();
    RecordBatch::try_new(
        sample_schema(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
        ],
    )
    .expect("build sample batch")
}

async fn write_dataset(uri: &str, batch: RecordBatch, mode: WriteMode) -> Dataset {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let params = WriteParams {
        mode,
        ..Default::default()
    };
    Dataset::write(reader, uri, Some(params))
        .await
        .expect("write lance dataset")
}

async fn create_minhash_index(dataset: &mut Dataset) {
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8}));
    dataset
        .create_index(&["text"], IndexType::MinHashLsh, None, &params, true)
        .await
        .expect("create MinHash LSH scalar index");
}

#[tokio::test]
async fn locate_fails_closed_when_column_or_minhash_index_is_missing() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");
    let dataset = write_dataset(uri, sample_batch(0..8), WriteMode::Create).await;

    let missing_col = locate_minhash_index(&dataset, &IndexConfig::new("missing_text")).await;
    assert!(matches!(
        missing_col,
        Err(LanceDedupError::MissingColumn { ref column }) if column == "missing_text"
    ));

    let missing_idx = locate_minhash_index(&dataset, &IndexConfig::new("text")).await;
    assert!(matches!(
        missing_idx,
        Err(LanceDedupError::MissingMinHashIndex { ref text_column, .. }) if text_column == "text"
    ));
}

#[tokio::test]
async fn locate_validates_segments_coverage_policy_and_deletion_vectors() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");
    let mut dataset = write_dataset(uri, sample_batch(0..10), WriteMode::Create).await;
    create_minhash_index(&mut dataset).await;

    // Fully covered index with all rows live.
    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate valid MinHash index");
    assert_eq!(located.text_column, "text");
    assert_eq!(located.num_segments(), 1);
    assert_eq!(located.params.num_hashes, 32);
    assert_eq!(located.params.num_bands, 8);
    assert_eq!(located.total_indexed_docs(), 10);
    assert_eq!(located.live_indexed_docs(), 10);
    assert_eq!(located.deleted_indexed_docs(), 0);
    assert!(located.uncovered_fragment_ids.is_empty());
    assert_gt!(located.segments[0].num_band_rows, 0);

    for global_idx in 0..10_u32 {
        assert!(located.is_live(global_idx));
        assert_eq!(located.resolve_global_doc(global_idx), Some((0, global_idx)));
        assert_eq!(located.global_doc_idx(0, global_idx), Some(global_idx));
    }

    // Delete two rows and verify the live mask filters out exactly those physical offsets.
    dataset
        .delete("id IN (1, 3)")
        .await
        .expect("delete rows 1 and 3");
    let after_delete = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate after delete");
    assert_eq!(after_delete.total_indexed_docs(), 10);
    assert_eq!(after_delete.live_indexed_docs(), 8);
    assert_eq!(after_delete.deleted_indexed_docs(), 2);

    for global_idx in 0..10_u32 {
        let addr = RowAddress::from(after_delete.row_addr(global_idx).expect("row addr"));
        let expected_live = addr.row_offset() != 1 && addr.row_offset() != 3;
        assert_eq!(after_delete.is_live(global_idx), expected_live);
    }

    // Append an unindexed fragment: Fail policy rejects; KeepUncovered proceeds.
    let dataset = write_dataset(uri, sample_batch(10..15), WriteMode::Append).await;
    let fail_res = locate_minhash_index(&dataset, &IndexConfig::new("text")).await;
    assert!(matches!(
        fail_res,
        Err(LanceDedupError::UncoveredFragments { ref uncovered_fragment_ids, .. })
            if uncovered_fragment_ids == &[1]
    ));

    let keep_cfg =
        IndexConfig::new("text").with_coverage_policy(PartialCoveragePolicy::KeepUncovered);
    let keep_res = locate_minhash_index(&dataset, &keep_cfg)
        .await
        .expect("keep uncovered fragments");
    assert_eq!(keep_res.uncovered_fragment_ids, vec![1]);
    assert_eq!(keep_res.total_fragments, 2);
    assert_eq!(keep_res.live_indexed_docs(), 8);
    assert_eq!(keep_res.deleted_indexed_docs(), 2);
}
