//! End-to-end workflow example demonstrating how callers combine `lance-dedup-rs`'s pure
//! read-only Arrow `RecordBatchReader` output with Lance branch isolation, non-destructive
//! `_rowaddr` column merge, and `BITMAP` scalar indexing.
//!
//! Run with:
//! ```bash
//! cargo run --release --example branch_and_bitmap_index
//! ```

use std::sync::Arc;

use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::Int32Type;
use lance::deps::arrow_array::{
    ArrayRef, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_core::ROW_ADDR;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use tempfile::tempdir;

use lance_dedup_rs::{
    ClusterConfig, LanceDedupConfig, LanceTextDeduplicator, OutputColumnConfig, WinnerConfig,
};

fn build_sample_batch() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
    ]));

    let dup = "zero rehash corpus deduplication consumes prebuilt lance minhash lsh scalar index";
    let near = "zero rehash corpus deduplication consumes prebuilt lance minhash lsh scalar table";
    let unique =
        "observational radio astronomy measures hydrogen emission lines across spiral galaxies";

    let ids = vec![0, 1, 2, 3, 4];
    let texts = vec![dup, dup, near, unique, ""];
    let scores = vec![0.40_f32, 0.99, 0.85, 0.70, 0.10];

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
        ],
    )
    .expect("build sample batch")
}

fn text_data_files(dataset: &Dataset) -> Vec<String> {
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

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let uri = dir.path().join("corpus.lance");
    let uri_str = uri.to_str().expect("utf8 path");

    // 1. Create a Lance dataset and build a MinHash LSH scalar index on `text`.
    let batch = build_sample_batch();
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        uri_str,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await?;

    let minhash_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh).with_params(
        &serde_json::json!({
            "num_hashes": 64,
            "num_bands": 16,
            "shingle_size": 3,
        }),
    );
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            None,
            &minhash_params,
            true,
        )
        .await?;

    // Logically delete row 1 (highest quality) to verify deleted rows never win.
    dataset.delete("id = 1").await?;
    let text_files_before = text_data_files(&dataset);

    // 2. Run pure read-only deduplication via `LanceTextDeduplicator`.
    let config = LanceDedupConfig::new("text")
        .with_cluster(ClusterConfig::new().with_non_transitive_rescue(0.5))
        .with_winner(WinnerConfig::highest_quality("quality"))
        .with_output(
            OutputColumnConfig::selected("selected")
                .with_cluster_id_column("dedup_cluster_id")
                .with_duplicate_of_column("duplicate_of"),
        );
    let dedup = LanceTextDeduplicator::try_new(config)?;

    let summary = dedup.inspect(&dataset).await?;
    println!(
        "Inspected MinHash index '{}': segments={}, hashes={}, bands={}, live_docs={}, deleted_docs={}",
        summary.index_name,
        summary.num_segments,
        summary.num_hashes,
        summary.num_bands,
        summary.live_indexed_docs,
        summary.deleted_indexed_docs,
    );

    let output = dedup.run(&dataset).await?;
    println!(
        "Dedup stats: live_rows={}, selected={}, duplicates={}, rescued={}",
        output.stats.total_live_rows,
        output.stats.selected_rows,
        output.stats.duplicate_rows,
        output.stats.rescued_docs,
    );

    // 3. Caller creates an isolated Lance branch and merges the Arrow stream on `_rowaddr`.
    let mut staging_branch = dataset
        .create_branch("dedup-staging", dataset.version().version, None)
        .await?;
    staging_branch
        .merge(output.batches, ROW_ADDR, ROW_ADDR)
        .await?;

    // Verify original `text` data files were never rewritten and `main` was untouched.
    assert_eq!(text_data_files(&staging_branch), text_files_before);
    assert!(dataset.schema().field("selected").is_none());

    // 4. Caller creates a BITMAP scalar index on the emitted `selected` boolean column.
    let bitmap_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    staging_branch
        .create_index(&["selected"], IndexType::Bitmap, None, &bitmap_params, true)
        .await?;

    // 5. Query surviving rows on the isolated branch via `WHERE selected = true`.
    let mut scan = staging_branch.scan();
    scan.filter("selected = true")?
        .project(&["id", "selected", "dedup_cluster_id"])?;
    let selected_batch = scan.try_into_batch().await?;

    let mut kept_ids: Vec<i32> = selected_batch["id"]
        .as_primitive::<Int32Type>()
        .values()
        .to_vec();
    kept_ids.sort_unstable();
    println!("Surviving row ids on branch 'dedup-staging': {kept_ids:?}");
    println!(
        "Main branch still clean (has `selected` column? {})",
        dataset.schema().field("selected").is_some()
    );

    Ok(())
}
