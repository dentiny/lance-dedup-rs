//! Benchmark comparing full-text MinHash rehashing (`corpus-dedup-fuzzy`) vs. zero-rehash
//! deduplication directly over a pre-built Lance MinHash LSH scalar index (`lance-dedup-rs`).
//!
//! Run with:
//! ```bash
//! cargo run --release --example bench_lance_dedup
//! ```

use std::sync::Arc;
use std::time::Instant;

use corpus_dedup_core::{Deduplicator, DocId, DocRecord, HighestQuality};
use corpus_dedup_fuzzy::{FuzzyConfig, FuzzyDeduplicator, LshConfig, MinHashConfig};
use futures::TryStreamExt;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::cast::AsArray;
use lance::deps::arrow_array::types::Float32Type;
use lance::deps::arrow_array::{
    ArrayRef, Float32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use tempfile::tempdir;

use lance_dedup_rs::{LanceDedupConfig, LanceTextDeduplicator, OutputColumnConfig, WinnerConfig};

const NUM_DOCS: usize = 5_000;
const NUM_HASHES: u32 = 128;
const NUM_BANDS: u32 = 16;

fn synthesize_corpus(num_docs: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
    ]));

    let mut texts = Vec::with_capacity(num_docs);
    let mut scores = Vec::with_capacity(num_docs);

    for i in 0..num_docs {
        // ~30% of documents form near-duplicate clusters; ~70% are distinct singletons.
        let base_id = if i % 10 < 3 { i / 10 } else { i + 100_000 };
        let mut doc = String::with_capacity(900);
        for w in 0..80 {
            doc.push_str(&format!("tok_{base_id}_{w} "));
        }
        // Slight per-copy perturbation for near-duplicates.
        doc.push_str(&format!("tail_variant_{}", i % 3));
        texts.push(doc);
        scores.push(((i * 37) % 1000) as f32 / 1000.0);
    }

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
        ],
    )
    .expect("build synthetic corpus batch")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let uri = dir.path().join("bench_corpus.lance");
    let uri_str = uri.to_str().expect("utf8 path");

    println!("Generating {NUM_DOCS} synthetic documents (~80 words each)...");
    let batch = synthesize_corpus(NUM_DOCS);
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

    let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh).with_params(
        &serde_json::json!({
            "num_hashes": NUM_HASHES,
            "num_bands": NUM_BANDS,
            "shingle_size": 3,
        }),
    );
    dataset
        .create_index(&["text"], IndexType::MinHashLsh, None, &index_params, true)
        .await?;

    // --- Path A: Baseline full-table text scan + MinHash rehash (`corpus-dedup-fuzzy`) ---
    let t0 = Instant::now();
    let mut scan = dataset.scan();
    scan.project(&["text", "quality"])?;
    let scanned_batches: Vec<RecordBatch> = scan.try_into_stream().await?.try_collect().await?;

    let mut owned_texts: Vec<String> = Vec::with_capacity(NUM_DOCS);
    let mut owned_scores: Vec<f32> = Vec::with_capacity(NUM_DOCS);
    for b in &scanned_batches {
        let text_arr = b["text"]
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Utf8 text");
        let score_arr = b["quality"].as_primitive::<Float32Type>();
        for row in 0..b.num_rows() {
            owned_texts.push(text_arr.value(row).to_string());
            owned_scores.push(score_arr.value(row));
        }
    }
    let docs: Vec<DocRecord<'_>> = owned_texts
        .iter()
        .zip(owned_scores.iter())
        .enumerate()
        .map(|(i, (text, &q))| DocRecord::from_text(DocId(i as u64), text).with_quality_score(q))
        .collect();

    let fuzzy_cfg = FuzzyConfig::new()
        .with_minhash(MinHashConfig::new().with_num_hashes(NUM_HASHES as usize))
        .with_lsh(LshConfig::new(
            NUM_BANDS as usize,
            (NUM_HASHES / NUM_BANDS) as usize,
        )?);
    let fuzzy = FuzzyDeduplicator::new(fuzzy_cfg, HighestQuality)?;
    let baseline_decisions = fuzzy.deduplicate(&docs)?;
    let baseline_dups = baseline_decisions.iter().filter(|d| d.is_duplicate).count();
    let baseline_elapsed = t0.elapsed();

    // --- Path B: Zero-rehash directly over Lance MinHash LSH Index (`lance-dedup-rs`) ---
    let t1 = Instant::now();
    let config = LanceDedupConfig::new("text")
        .with_winner(WinnerConfig::highest_quality("quality"))
        .with_output(OutputColumnConfig::selected("selected"));
    let dedup = LanceTextDeduplicator::try_new(config)?;
    let output = dedup.run(&dataset).await?;
    let mut emitted_rows = 0_usize;
    for batch_res in output.batches {
        emitted_rows += batch_res?.num_rows();
    }
    let zero_rehash_elapsed = t1.elapsed();

    let speedup = baseline_elapsed.as_secs_f64() / zero_rehash_elapsed.as_secs_f64().max(1e-9);
    println!("\n=== Benchmark Summary ({NUM_DOCS} docs, k={NUM_HASHES}, b={NUM_BANDS}) ===");
    println!(
        "Baseline (scan text + rehash):  {:>8.2?}  ({:.0} docs/s, duplicates={baseline_dups})",
        baseline_elapsed,
        NUM_DOCS as f64 / baseline_elapsed.as_secs_f64(),
    );
    println!(
        "Zero-rehash (lance-dedup-rs):   {:>8.2?}  ({:.0} docs/s, duplicates={}, emitted_rows={emitted_rows})",
        zero_rehash_elapsed,
        NUM_DOCS as f64 / zero_rehash_elapsed.as_secs_f64(),
        output.stats.duplicate_rows,
    );
    println!("Speedup:                        {speedup:>7.2}x");

    Ok(())
}
