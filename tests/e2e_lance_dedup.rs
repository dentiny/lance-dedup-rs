//! End-to-end integration tests for the high-level read-only [`LanceTextDeduplicator`] facade.

use std::cmp::Ordering;
use std::sync::Arc;

use corpus_dedup_core::{DocMeta, WinnerPolicy};
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::UInt64Type;
use lance::deps::arrow_array::{
    ArrayRef, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::{CreateIndexBuilder, DatasetIndexExt};
use lance::Dataset;
use lance_core::ROW_ADDR;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use more_asserts::assert_gt;
use tempfile::tempdir;

use lance_dedup_rs::{
    ClusterConfig, LanceDedupConfig, LanceDedupStats, LanceTextDeduplicator, OutputColumnConfig,
    WinnerConfig,
};

fn corpus_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
    ]))
}

fn corpus_batch(rows: &[(i32, &str, f32)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
    let texts: Vec<&str> = rows.iter().map(|(_, text, _)| *text).collect();
    let scores: Vec<f32> = rows.iter().map(|(_, _, q)| *q).collect();
    RecordBatch::try_new(
        corpus_schema(),
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
        ],
    )
    .expect("build corpus batch")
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

fn minhash_params() -> ScalarIndexParams {
    ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 64, "num_bands": 16, "shingle_size": 3}))
}

#[tokio::test]
async fn facade_inspects_and_runs_end_to_end_reusable_across_datasets() {
    let dir = tempdir().expect("tempdir");
    let ds1_uri = dir.path().join("ds1.lance");
    let ds2_uri = dir.path().join("ds2.lance");
    let ds1_str = ds1_uri.to_str().expect("utf8 ds1");
    let ds2_str = ds2_uri.to_str().expect("utf8 ds2");

    let dup = "zero rehash corpus deduplication consumes prebuilt lance minhash lsh scalar index";
    let unique =
        "plate tectonics subduction zones generate deep oceanic trenches and volcanic arcs";

    // Dataset 1: 2 segments, 1 duplicate pair + 1 unique + 1 deleted row.
    write_dataset(
        ds1_str,
        corpus_batch(&[(0, dup, 0.3), (1, dup, 0.95)]),
        WriteMode::Create,
    )
    .await;
    let mut ds1 = write_dataset(
        ds1_str,
        corpus_batch(&[(2, dup, 0.7), (3, unique, 0.5)]),
        WriteMode::Append,
    )
    .await;

    let fragments = ds1.get_fragments();
    let params = minhash_params();
    let mut staged = Vec::with_capacity(fragments.len());
    for frag in &fragments {
        staged.push(
            CreateIndexBuilder::new(&mut ds1, &["text"], IndexType::MinHashLsh, &params)
                .name("text_minhash".to_string())
                .fragments(vec![frag.id() as u32])
                .execute_uncommitted()
                .await
                .expect("stage segment"),
        );
    }
    ds1.commit_existing_index_segments("text_minhash", "text", staged)
        .await
        .expect("commit 2 segments");
    ds1.delete("id = 1").await.expect("delete former winner");

    // Dataset 2: single segment with an identical pair.
    let mut ds2 = write_dataset(
        ds2_str,
        corpus_batch(&[(0, dup, 0.8), (1, dup, 0.2)]),
        WriteMode::Create,
    )
    .await;
    ds2.create_index(&["text"], IndexType::MinHashLsh, None, &params, true)
        .await
        .expect("create ds2 index");

    // One reusable deduplicator runs cleanly on both datasets without mutating either.
    let config = LanceDedupConfig::new("text")
        .with_cluster(ClusterConfig::new().with_non_transitive_rescue(0.5))
        .with_winner(WinnerConfig::highest_quality("quality"))
        .with_output(
            OutputColumnConfig::selected("selected")
                .with_cluster_id_column("cluster_id")
                .with_duplicate_of_column("duplicate_of"),
        );
    let dedup = LanceTextDeduplicator::try_new(config).expect("valid deduplicator");

    let summary = dedup.inspect(&ds1).await.expect("inspect ds1");
    assert_eq!(summary.num_segments, 2);
    assert_eq!(summary.num_hashes, 64);
    assert_eq!(summary.num_bands, 16);
    assert_eq!(summary.total_indexed_docs, 4);
    assert_eq!(summary.live_indexed_docs, 3);
    assert_eq!(summary.deleted_indexed_docs, 1);

    let out1 = dedup.run(&ds1).await.expect("run on ds1");
    assert_eq!(out1.stats.total_live_rows, 3);
    assert_eq!(out1.stats.selected_rows, 2);
    assert_eq!(out1.stats.duplicate_rows, 1);
    assert_gt!(out1.stats.buckets_scanned, 0);

    // Stats round-trip cleanly through serde_json for observability.
    let stats_json = serde_json::to_string(&out1.stats).expect("serialize stats");
    let decoded_stats: LanceDedupStats =
        serde_json::from_str(&stats_json).expect("deserialize stats");
    assert_eq!(decoded_stats, out1.stats);

    let batches1: Vec<RecordBatch> = out1
        .batches
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect ds1 batches");
    let total_rows1: usize = batches1.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows1, 3);

    // Reuse the exact same deduplicator on Dataset 2.
    let out2 = dedup.run(&ds2).await.expect("run on ds2");
    assert_eq!(out2.stats.index.num_segments, 1);
    assert_eq!(out2.stats.total_live_rows, 2);
    assert_eq!(out2.stats.selected_rows, 1);
    assert_eq!(out2.stats.duplicate_rows, 1);
}

struct HighestRowAddrPolicy;

impl WinnerPolicy for HighestRowAddrPolicy {
    fn compare(&self, candidate: &DocMeta, incumbent: &DocMeta) -> Ordering {
        candidate.id.cmp(&incumbent.id)
    }
}

#[tokio::test]
async fn facade_supports_custom_winner_policy() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().join("custom_policy.lance");
    let uri_str = uri.to_str().expect("utf8 uri");

    let dup = "custom winner policy selects the highest physical row address in duplicate cluster";
    let mut dataset = write_dataset(
        uri_str,
        corpus_batch(&[(0, dup, 0.9), (1, dup, 0.1)]),
        WriteMode::Create,
    )
    .await;
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            None,
            &minhash_params(),
            true,
        )
        .await
        .expect("create index");

    let config = LanceDedupConfig::new("text")
        .with_output(OutputColumnConfig::selected("selected").with_duplicate_of_column("dup_of"));
    let dedup =
        LanceTextDeduplicator::with_policy(config, HighestRowAddrPolicy).expect("custom dedup");

    let out = dedup.run(&dataset).await.expect("run custom policy");
    let batches: Vec<RecordBatch> = out
        .batches
        .collect::<std::result::Result<Vec<_>, _>>()
        .expect("collect custom batches");
    assert_eq!(batches.len(), 1);
    let b = &batches[0];
    // Row 1 (higher `_rowaddr = 1`) must win over Row 0 (`_rowaddr = 0`).
    assert_eq!(
        b[ROW_ADDR].as_primitive::<UInt64Type>().values().as_ref(),
        &[0_u64, 1]
    );
    assert!(!b["selected"].as_boolean().value(0));
    assert!(b["selected"].as_boolean().value(1));
    assert_eq!(b["dup_of"].as_primitive::<UInt64Type>().value(0), 1);
}
