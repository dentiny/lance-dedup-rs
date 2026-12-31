//! Integration tests for non-destructive column emission, branch isolation, column conflict
//! protection, streaming Arrow `RecordBatchReader`, and zero-copy selection views.

use std::sync::Arc;

use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::{Int32Type, UInt32Type, UInt64Type};
use lance::deps::arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use more_asserts::assert_gt;
use tempfile::tempdir;

use lance_dedup_rs::{
    build_decision_batch_reader, cluster_minhash_index, emit_dedup_columns, locate_minhash_index,
    ClusterConfig, ColumnConflictPolicy, IndexConfig, LanceDedupError, OutputColumnConfig,
    SelectionViewReceipt, WinnerConfig,
};

fn table_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
        Field::new("hygiene_pass", DataType::Boolean, true),
    ]))
}

fn build_table_batch(rows: &[(i32, &str, f32, Option<bool>)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(id, _, _, _)| *id).collect();
    let texts: Vec<&str> = rows.iter().map(|(_, text, _, _)| *text).collect();
    let scores: Vec<f32> = rows.iter().map(|(_, _, q, _)| *q).collect();
    let hygiene: Vec<Option<bool>> = rows.iter().map(|(_, _, _, h)| *h).collect();

    RecordBatch::try_new(
        table_schema(),
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
            Arc::new(BooleanArray::from(hygiene)) as ArrayRef,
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
async fn emit_adds_columns_without_rewriting_text_supports_conflict_and_selection_view() {
    let dir = tempdir().expect("tempdir");
    let ds_uri = dir.path().join("corpus.lance");
    let ds_uri_str = ds_uri.to_str().expect("utf8 ds uri");
    let view_uri = dir.path().join("selection_view.lance");
    let view_uri_str = view_uri.to_str().expect("utf8 view uri");

    let dup = "lance zero copy columnar storage with minhash lsh scalar index deduplication";
    let unique = "astronomical spectroscopy reveals chemical composition of distant exoplanet atmospheres";

    let batch = build_table_batch(&[
        (0, dup, 0.4, Some(true)),
        (1, dup, 0.9, Some(true)),
        (2, unique, 0.7, Some(false)),
        (3, "", 0.1, Some(true)), // Tokenless row: omitted from MinHash, must remain selected.
    ]);
    let mut dataset = write_dataset(ds_uri_str, batch, WriteMode::Create).await;
    create_minhash_index(&mut dataset).await;

    let text_files_before = text_data_file_paths(&dataset);
    assert!(!text_files_before.is_empty());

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

    // 1. Stream-style Arrow RecordBatchReader works cleanly without mutating the dataset.
    let stream_cfg = OutputColumnConfig::selected("selected").with_cluster_id_column("cluster_id");
    let reader = build_decision_batch_reader(&dataset, &cluster.decisions, &stream_cfg, 2)
        .await
        .expect("build stream reader");
    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect decision batches");
    assert_eq!(batches.len(), 2);
    let streamed_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(streamed_rows, 4);

    // 2. Non-destructive emit with audit columns, hygiene narrowing, and selection view.
    let output_cfg = OutputColumnConfig::selected("selected")
        .with_cluster_id_column("dedup_cluster_id")
        .with_duplicate_of_column("duplicate_of")
        .with_hygiene_pass_column("hygiene_pass")
        .with_selection_view_uri(view_uri_str);

    let emit_res = emit_dedup_columns(&mut dataset, "text", &cluster.decisions, &output_cfg)
        .await
        .expect("emit dedup columns");
    assert_eq!(emit_res.total_live_rows, 4);
    assert_eq!(emit_res.selected_rows, 3);
    assert_eq!(emit_res.duplicate_rows, 1);
    assert_gt!(emit_res.dataset_version, 1);

    // Prove original `text` data files were NEVER rewritten!
    let text_files_after = text_data_file_paths(&dataset);
    assert_eq!(text_files_after, text_files_before);

    // Query back using `WHERE selected = true`.
    let mut scan = dataset.scan();
    scan.filter("selected = true")
        .expect("filter")
        .project(&["id", "selected", "hygiene_pass", "duplicate_of"])
        .expect("project");
    let selected_batch = scan.try_into_batch().await.expect("scan selected rows");
    assert_eq!(selected_batch.num_rows(), 3);
    let mut selected_ids: Vec<i32> = selected_batch
        .column_by_name("id")
        .expect("id col")
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    selected_ids.sort_unstable();
    assert_eq!(selected_ids, vec![1, 2, 3]);

    // Verify row 0 (duplicate) had hygiene_pass monotonically narrowed from true -> false.
    let mut dup_scan = dataset.scan();
    dup_scan
        .filter("id = 0")
        .expect("filter dup")
        .project(&["selected", "hygiene_pass", "duplicate_of"])
        .expect("project dup");
    let dup_batch = dup_scan.try_into_batch().await.expect("scan dup row");
    assert_eq!(dup_batch.num_rows(), 1);
    assert!(!dup_batch["selected"].as_boolean().value(0));
    assert!(!dup_batch["hygiene_pass"].as_boolean().value(0));
    assert!(!dup_batch["duplicate_of"].is_null(0));

    // Verify selection view Lance dataset + JSON receipt.
    let sv = emit_res.selection_view.expect("selection view result");
    let receipt_path = sv.receipt_path.expect("local receipt path");
    let receipt_json = std::fs::read_to_string(&receipt_path).expect("read receipt");
    let decoded_receipt: SelectionViewReceipt =
        serde_json::from_str(&receipt_json).expect("parse receipt");
    assert_eq!(decoded_receipt, sv.receipt);
    assert_eq!(decoded_receipt.selected_rows, 3);
    assert_eq!(decoded_receipt.duplicate_rows, 1);

    let view_ds = Dataset::open(&sv.uri).await.expect("open selection view");
    let view_batch = view_ds
        .scan()
        .try_into_batch()
        .await
        .expect("scan selection view");
    assert_eq!(view_batch.num_rows(), 1);
    assert_eq!(
        view_batch["fragment_id"]
            .as_primitive::<UInt32Type>()
            .value(0),
        0
    );
    assert_eq!(
        view_batch["row_count"]
            .as_primitive::<UInt64Type>()
            .value(0),
        3
    );

    // 3. Re-emitting onto existing `selected` column with Fail policy must fail closed.
    let conflict_err = emit_dedup_columns(
        &mut dataset,
        "text",
        &cluster.decisions,
        &OutputColumnConfig::selected("selected"),
    )
    .await;
    assert!(matches!(
        conflict_err,
        Err(LanceDedupError::OutputColumnExists { ref column }) if column == "selected"
    ));

    // 4. Overwrite policy with IsDuplicate polarity replaces the column cleanly without rewriting text.
    let overwrite_cfg = OutputColumnConfig::is_duplicate("selected")
        .with_conflict_policy(ColumnConflictPolicy::Overwrite);
    emit_dedup_columns(&mut dataset, "text", &cluster.decisions, &overwrite_cfg)
        .await
        .expect("overwrite existing column");
    assert_eq!(text_data_file_paths(&dataset), text_files_before);
    let mut flipped_scan = dataset.scan();
    flipped_scan
        .filter("selected = true")
        .expect("filter flipped");
    let flipped = flipped_scan.try_into_batch().await.expect("scan flipped");
    assert_eq!(flipped.num_rows(), 1);
}

#[tokio::test]
async fn emit_supports_branch_isolation_leaving_main_untouched() {
    let dir = tempdir().expect("tempdir");
    let ds_uri = dir.path().join("branched.lance");
    let ds_uri_str = ds_uri.to_str().expect("utf8 ds uri");

    let dup = "branch isolation lets teams validate deduplication results before promoting to main";
    let batch = build_table_batch(&[(0, dup, 0.2, Some(true)), (1, dup, 0.8, Some(true))]);
    let mut dataset = write_dataset(ds_uri_str, batch, WriteMode::Create).await;
    create_minhash_index(&mut dataset).await;

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate");
    let cluster = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster");

    let branch_cfg = OutputColumnConfig::selected("selected").with_branch("dedup-staging");
    let res = emit_dedup_columns(&mut dataset, "text", &cluster.decisions, &branch_cfg)
        .await
        .expect("emit on branch");
    assert_eq!(res.branch.as_deref(), Some("dedup-staging"));

    // Main branch does NOT have the `selected` column.
    let reopened_main = Dataset::open(ds_uri_str).await.expect("reopen main");
    assert!(reopened_main.schema().field("selected").is_none());

    // Isolated branch DOES have `selected` with 1 selected and 1 duplicate.
    let branch_ds = reopened_main
        .checkout_branch("dedup-staging")
        .await
        .expect("checkout dedup-staging");
    assert!(branch_ds.schema().field("selected").is_some());
    let mut branch_scan = branch_ds.scan();
    branch_scan
        .filter("selected = true")
        .expect("filter branch");
    let kept = branch_scan.try_into_batch().await.expect("scan branch");
    assert_eq!(kept.num_rows(), 1);
}

#[tokio::test]
async fn emit_aligns_correctly_when_dataset_has_deleted_rows() {
    let dir = tempdir().expect("tempdir");
    let ds_uri = dir.path().join("with_deletes.lance");
    let ds_uri_str = ds_uri.to_str().expect("utf8 ds uri");
    let view_uri = dir.path().join("with_deletes_view.lance");
    let view_uri_str = view_uri.to_str().expect("utf8 view uri");

    let dup = "deletion vector alignment test ensures deleted physical rows stay masked on merge";
    let unique_a = "geological stratigraphy of cambrian trilobite fossils in burgess shale outcrops";
    let unique_b = "acoustic resonance inside handcrafted spruce violin soundboards and bridges";

    // Write 2 fragments (3 rows each = 6 physical rows).
    write_dataset(
        ds_uri_str,
        build_table_batch(&[
            (0, dup, 0.4, Some(true)),
            (1, dup, 0.99, Some(true)), // Highest quality, will be deleted before dedup!
            (2, unique_a, 0.6, Some(true)),
        ]),
        WriteMode::Create,
    )
    .await;
    let mut dataset = write_dataset(
        ds_uri_str,
        build_table_batch(&[
            (3, dup, 0.8, Some(true)), // Should become the surviving winner after id=1 is deleted.
            (4, unique_b, 0.5, Some(true)), // Will be deleted before dedup.
            (5, "", 0.1, Some(true)),       // Tokenless live row: stays selected.
        ]),
        WriteMode::Append,
    )
    .await;
    create_minhash_index(&mut dataset).await;

    // Delete one row in each fragment (physical offset 1 in frag 0, physical offset 1 in frag 1).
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
        .with_duplicate_of_column("duplicate_of")
        .with_hygiene_pass_column("hygiene_pass")
        .with_selection_view_uri(view_uri_str);

    // Stream reader emits exactly the 4 live rows with non-null `selected: Boolean`.
    let reader = build_decision_batch_reader(&dataset, &cluster.decisions, &output_cfg, 64)
        .await
        .expect("build reader with deletes");
    let streamed: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect streamed batches");
    let streamed_rows: usize = streamed.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(streamed_rows, 4);
    for b in &streamed {
        assert_eq!(b["selected"].null_count(), 0);
    }

    // Emit columns non-destructively onto the dataset containing deletion vectors.
    let emit_res = emit_dedup_columns(&mut dataset, "text", &cluster.decisions, &output_cfg)
        .await
        .expect("emit with deletes");
    assert_eq!(emit_res.total_live_rows, 4);
    assert_eq!(emit_res.selected_rows, 3);
    assert_eq!(emit_res.duplicate_rows, 1);
    assert_eq!(text_data_file_paths(&dataset), text_files_before);

    // Scan back all live rows: only {0, 2, 3, 5} exist; {2, 3, 5} are selected; {0} is duplicate.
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

    // Verify selection view reflects only live selected rows across both fragments (1 + 2 = 3).
    let sv = emit_res.selection_view.expect("selection view");
    assert_eq!(sv.receipt.total_live_rows, 4);
    assert_eq!(sv.receipt.selected_rows, 3);
    assert_eq!(sv.receipt.duplicate_rows, 1);
    assert_eq!(sv.receipt.fragment_count, 2);
}
