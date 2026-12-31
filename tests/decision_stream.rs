//! Integration tests for read-only `_rowaddr`-aligned Arrow `RecordBatchReader` emission,
//! custom column naming/polarity, deleted-row alignment, and caller-side `Dataset::merge`.

use std::sync::Arc;

use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::{Int32Type, UInt64Type};
use lance::deps::arrow_array::{
    Array, ArrayRef, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, RecordBatchReader,
    StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_core::ROW_ADDR;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use tempfile::tempdir;

use lance_dedup_rs::{
    build_decision_batch_reader, cluster_minhash_index, locate_minhash_index, ClusterConfig,
    IndexConfig, OutputColumnConfig, WinnerConfig,
};

fn table_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
    ]))
}

fn build_table_batch(rows: &[(i32, &str, f32)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
    let texts: Vec<&str> = rows.iter().map(|(_, text, _)| *text).collect();
    let scores: Vec<f32> = rows.iter().map(|(_, _, q)| *q).collect();

    RecordBatch::try_new(
        table_schema(),
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
        ],
    )
    .expect("build table batch")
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
        .expect("write dataset")
}

async fn create_minhash_index(dataset: &mut Dataset) {
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 64, "num_bands": 16, "shingle_size": 3}));
    dataset
        .create_index(&["text"], IndexType::MinHashLsh, None, &params, true)
        .await
        .expect("create MinHash LSH index");
}

fn text_data_file_paths(dataset: &Dataset) -> Vec<String> {
    let text_field_id = dataset.schema().field("text").expect("text field").id;
    let mut paths: Vec<String> = dataset
        .fragments()
        .iter()
        .flat_map(|frag| frag.files.iter())
        .filter(|df| df.fields.contains(&text_field_id))
        .map(|df| df.path.clone())
        .collect();
    paths.sort();
    paths
}

#[tokio::test]
async fn decision_batch_reader_emits_user_named_schema_without_mutating_dataset() {
    let dir = tempdir().expect("tempdir");
    let ds_uri = dir.path().join("corpus.lance");
    let ds_uri_str = ds_uri.to_str().expect("utf8 ds uri");

    let dup = "lance zero copy columnar storage with minhash lsh scalar index deduplication";
    let unique =
        "astronomical spectroscopy reveals chemical composition of distant exoplanet atmospheres";

    let batch = build_table_batch(&[
        (0, dup, 0.4),
        (1, dup, 0.9),
        (2, unique, 0.7),
        (3, "", 0.1), // Tokenless row: omitted from MinHash, defaults to selected = true.
    ]);
    let mut dataset = write_dataset(ds_uri_str, batch, WriteMode::Create).await;
    create_minhash_index(&mut dataset).await;
    let version_before = dataset.version().version;

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate index");
    let cluster = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster index");

    // Selected polarity with user-chosen column names and small batch_size = 2.
    let output_cfg = OutputColumnConfig::selected("keep_row")
        .with_cluster_id_column("cid")
        .with_duplicate_of_column("dup_of")
        .with_batch_size(2);

    let reader = build_decision_batch_reader(&dataset, &cluster.decisions, &output_cfg)
        .await
        .expect("build decision reader");
    assert_eq!(reader.total_live_rows(), 4);

    let schema = reader.schema();
    assert_eq!(schema.fields().len(), 4);
    assert_eq!(schema.field(0).name(), ROW_ADDR);
    assert!(!schema.field(0).is_nullable());
    assert_eq!(schema.field(1).name(), "keep_row");
    assert!(!schema.field(1).is_nullable());
    assert_eq!(schema.field(2).name(), "cid");
    assert!(!schema.field(2).is_nullable());
    assert_eq!(schema.field(3).name(), "dup_of");
    assert!(schema.field(3).is_nullable());

    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect batches");
    assert_eq!(batches.len(), 2);

    // Row 0 is duplicate of row 1; rows 1, 2, 3 are selected.
    let b0 = &batches[0];
    assert_eq!(
        b0[ROW_ADDR].as_primitive::<UInt64Type>().values().as_ref(),
        &[0_u64, 1]
    );
    assert!(!b0["keep_row"].as_boolean().value(0));
    assert!(b0["keep_row"].as_boolean().value(1));
    assert_eq!(b0["dup_of"].as_primitive::<UInt64Type>().value(0), 1);
    assert!(b0["dup_of"].is_null(1));

    let b1 = &batches[1];
    assert_eq!(
        b1[ROW_ADDR].as_primitive::<UInt64Type>().values().as_ref(),
        &[2_u64, 3]
    );
    assert!(b1["keep_row"].as_boolean().value(0));
    assert!(b1["keep_row"].as_boolean().value(1));
    assert!(b1["dup_of"].is_null(0));
    assert!(b1["dup_of"].is_null(1));

    // Verify reverse polarity (`IsDuplicate`).
    let dup_cfg = OutputColumnConfig::is_duplicate("is_dup");
    let dup_reader = build_decision_batch_reader(&dataset, &cluster.decisions, &dup_cfg)
        .await
        .expect("build is_duplicate reader");
    let dup_batches: Vec<RecordBatch> = dup_reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect dup batches");
    assert_eq!(dup_batches.len(), 1);
    assert!(dup_batches[0]["is_dup"].as_boolean().value(0));
    assert!(!dup_batches[0]["is_dup"].as_boolean().value(1));
    assert!(!dup_batches[0]["is_dup"].as_boolean().value(2));
    assert!(!dup_batches[0]["is_dup"].as_boolean().value(3));

    // Dataset itself was never mutated.
    assert_eq!(dataset.version().version, version_before);
    assert!(dataset.schema().field("keep_row").is_none());
}

#[tokio::test]
async fn decision_batch_reader_aligns_with_deleted_rows_and_merges_cleanly_on_caller_side() {
    let dir = tempdir().expect("tempdir");
    let ds_uri = dir.path().join("with_deletes.lance");
    let ds_uri_str = ds_uri.to_str().expect("utf8 ds uri");

    let dup = "deletion vector alignment test ensures deleted physical rows stay masked on merge";
    let unique_a =
        "geological stratigraphy of cambrian trilobite fossils in burgess shale outcrops";
    let unique_b = "acoustic resonance inside handcrafted spruce violin soundboards and bridges";

    // Write 2 fragments (3 rows each = 6 physical rows).
    write_dataset(
        ds_uri_str,
        build_table_batch(&[
            (0, dup, 0.4),
            (1, dup, 0.99), // Highest quality, deleted before dedup.
            (2, unique_a, 0.6),
        ]),
        WriteMode::Create,
    )
    .await;
    let mut dataset = write_dataset(
        ds_uri_str,
        build_table_batch(&[
            (3, dup, 0.8),      // Becomes surviving winner after id=1 is deleted.
            (4, unique_b, 0.5), // Deleted before dedup.
            (5, "", 0.1),       // Tokenless live row: stays selected.
        ]),
        WriteMode::Append,
    )
    .await;
    create_minhash_index(&mut dataset).await;

    dataset
        .delete("id IN (1, 4)")
        .await
        .expect("delete rows 1 and 4");

    let text_files_before = text_data_file_paths(&dataset);
    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate with deletes");
    let cluster = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster with deletes");

    let output_cfg = OutputColumnConfig::selected("selected")
        .with_cluster_id_column("dedup_cluster_id")
        .with_duplicate_of_column("duplicate_of");

    let reader = build_decision_batch_reader(&dataset, &cluster.decisions, &output_cfg)
        .await
        .expect("build reader with deletes");
    assert_eq!(reader.total_live_rows(), 4);

    // Caller decides how to persist (e.g. direct non-destructive Lance merge on `_rowaddr`).
    dataset
        .merge(reader, ROW_ADDR, ROW_ADDR)
        .await
        .expect("caller merge onto dataset with deletions");

    assert_eq!(text_data_file_paths(&dataset), text_files_before);
    assert_eq!(dataset.count_rows(None).await.expect("count live rows"), 4);

    let mut sel_scan = dataset.scan();
    sel_scan
        .filter("selected = true")
        .expect("filter selected")
        .project(&["id", "selected"])
        .expect("project");
    let sel_batch = sel_scan.try_into_batch().await.expect("scan selected");
    assert_eq!(sel_batch["selected"].null_count(), 0);
    let mut sel_ids: Vec<i32> = sel_batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    sel_ids.sort_unstable();
    assert_eq!(sel_ids, vec![2, 3, 5]);
}
