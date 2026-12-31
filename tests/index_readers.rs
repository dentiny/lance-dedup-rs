//! Integration tests for single-segment and multi-segment `bands.lance` streaming merge and
//! on-demand `u16` `signatures.lance` reading.

use std::collections::HashSet;
use std::sync::Arc;

use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::{CreateIndexBuilder, DatasetIndexExt};
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use more_asserts::{assert_ge, assert_gt, assert_lt};
use tempfile::tempdir;

use lance_dedup_rs::{
    estimate_jaccard_u16, fetch_signatures, locate_minhash_index, BandPosting, BandsMergeReader,
    IndexConfig,
};

fn sample_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]))
}

fn build_batch(rows: &[(i32, &str)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(id, _)| *id).collect();
    let texts: Vec<&str> = rows.iter().map(|(_, text)| *text).collect();
    RecordBatch::try_new(
        sample_schema(),
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
        ],
    )
    .expect("build sample batch")
}

async fn write_batch(uri: &str, batch: RecordBatch, mode: WriteMode) -> Dataset {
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

fn minhash_params() -> ScalarIndexParams {
    ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
        .with_params(&serde_json::json!({"num_hashes": 64, "num_bands": 16}))
}

#[tokio::test]
async fn single_segment_bands_reader_streams_sorted_postings_and_filters_deleted_rows() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");

    let dup_text = "the quick brown fox jumps over the lazy dog near the quiet river bank";
    let near_dup = "the quick brown fox jumps over the lazy dog near the quiet stream bank";
    let unique_text = "quantum entanglement and superconducting qubits in dilution refrigerators";

    let batch = build_batch(&[
        (0, dup_text),
        (1, dup_text),
        (2, near_dup),
        (3, unique_text),
    ]);
    let mut dataset = write_batch(uri, batch, WriteMode::Create).await;
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            None,
            &minhash_params(),
            true,
        )
        .await
        .expect("create single-segment MinHash index");

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate single-segment index");
    assert_eq!(located.num_segments(), 1);
    assert!(located.live_mask.all_live_fast_path());

    // Stream postings with tiny batch size to exercise multi-refill cursor behavior.
    let mut reader = BandsMergeReader::open_with_batch_rows(&located, 7)
        .await
        .expect("open bands reader");
    let mut all_postings = Vec::new();
    let mut chunk = Vec::new();
    while reader.next_batch(&mut chunk, 11).await.expect("next batch") > 0 {
        all_postings.extend_from_slice(&chunk);
    }
    assert_eq!(all_postings.len(), 4 * 16);
    for pair in all_postings.windows(2) {
        assert_ge!(pair[1], pair[0]);
    }

    // Delete row 1 and ensure no postings for row 1 are emitted.
    dataset.delete("id = 1").await.expect("delete row 1");
    let after_del = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate after delete");
    assert_eq!(after_del.deleted_indexed_docs(), 1);

    let deleted_global = (0..after_del.total_indexed_docs() as u32)
        .find(|&g| RowAddress::from(after_del.row_addr(g).expect("row addr")).row_offset() == 1)
        .expect("deleted doc global index");

    let mut del_reader = BandsMergeReader::open(&after_del)
        .await
        .expect("open filtered bands reader");
    let mut docs = Vec::new();
    let mut seen_postings = 0;
    while del_reader
        .next_bucket(&mut docs)
        .await
        .expect("next bucket")
        .is_some()
    {
        for &g in &docs {
            assert_ne!(g, deleted_global);
            seen_postings += 1;
        }
    }
    assert_eq!(seen_postings, 3 * 16);
}

#[tokio::test]
async fn multi_segment_s_way_merge_and_u16_signature_fetch_work_across_segments() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");

    let shared_article =
        "rust zero rehash deduplication over lance minhash lsh scalar index segments in streaming order";
    let near_article =
        "rust zero rehash deduplication over lance minhash lsh scalar index segments in batch order";
    let unrelated_a =
        "medieval botanical manuscripts describing alpine herbs and mountain monastery gardens";
    let unrelated_b =
        "orbital mechanics of jupiter moons europa ganymede callisto and volcanic io tidal heating";

    // Write 3 separate fragments so we can commit 3 distinct MinHash LSH segments.
    write_batch(
        uri,
        build_batch(&[(0, shared_article), (1, unrelated_a)]),
        WriteMode::Create,
    )
    .await;
    write_batch(
        uri,
        build_batch(&[(2, shared_article), (3, unrelated_b)]),
        WriteMode::Append,
    )
    .await;
    let mut dataset = write_batch(uri, build_batch(&[(4, near_article)]), WriteMode::Append).await;

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 3);

    let params = minhash_params();
    let mut staged = Vec::with_capacity(fragments.len());
    for fragment in &fragments {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params)
                .name("text_minhash".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .expect("build per-fragment MinHash segment"),
        );
    }
    dataset
        .commit_existing_index_segments("text_minhash", "text", staged)
        .await
        .expect("commit 3-segment MinHash index");

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate 3-segment index");
    assert_eq!(located.num_segments(), 3);
    assert_eq!(located.total_indexed_docs(), 5);

    // Stream via S-way min-heap merge with small per-segment batches.
    let mut reader = BandsMergeReader::open_with_batch_rows(&located, 5)
        .await
        .expect("open multi-segment merge reader");

    let mut prev: Option<BandPosting> = None;
    let mut total_postings = 0;
    let mut cross_segment_buckets = 0;
    let mut bucket_docs = Vec::new();

    while let Some(band_key) = reader
        .next_bucket(&mut bucket_docs)
        .await
        .expect("next merged bucket")
    {
        assert!(!bucket_docs.is_empty());
        let mut distinct_segs = HashSet::new();
        for &global_doc_idx in &bucket_docs {
            let posting = BandPosting {
                band_key,
                global_doc_idx,
            };
            if let Some(p) = prev {
                assert_gt!(posting, p);
            }
            prev = Some(posting);
            total_postings += 1;

            let (seg_idx, _) = located
                .resolve_global_doc(global_doc_idx)
                .expect("resolve segment");
            distinct_segs.insert(seg_idx);
        }
        if distinct_segs.len() >= 2 {
            cross_segment_buckets += 1;
        }
    }

    assert_eq!(total_postings, 5 * 16);
    assert_ge!(cross_segment_buckets, 16);

    // Fetch u16 signatures across all 3 segments (including duplicate/unsorted IDs) and verify Jaccard.
    let doc_by_frag_offset = |frag_id: u32, offset: u32| -> u32 {
        (0..located.total_indexed_docs() as u32)
            .find(|&g| {
                let addr = RowAddress::from(located.row_addr(g).expect("row addr"));
                addr.fragment_id() == frag_id && addr.row_offset() == offset
            })
            .expect("find global doc index")
    };

    let doc_shared_0 = doc_by_frag_offset(0, 0);
    let doc_unrelated_a = doc_by_frag_offset(0, 1);
    let doc_shared_1 = doc_by_frag_offset(1, 0);
    let doc_near_2 = doc_by_frag_offset(2, 0);

    let sigs = fetch_signatures(
        &located,
        &[
            doc_near_2,
            doc_shared_0,
            doc_shared_1,
            doc_shared_0,
            doc_unrelated_a,
        ],
    )
    .await
    .expect("fetch multi-segment signatures");
    assert_eq!(sigs.num_hashes(), 64);
    assert_eq!(sigs.len(), 4);

    let j_exact = estimate_jaccard_u16(
        sigs.get(doc_shared_0).expect("sig 0"),
        sigs.get(doc_shared_1).expect("sig 1"),
    )
    .expect("exact jaccard");
    assert_eq!(j_exact, 1.0);

    let j_near = estimate_jaccard_u16(
        sigs.get(doc_shared_0).expect("sig 0"),
        sigs.get(doc_near_2).expect("sig 2"),
    )
    .expect("near jaccard");
    assert_gt!(j_near, 0.5);

    let j_unrelated = estimate_jaccard_u16(
        sigs.get(doc_shared_0).expect("sig 0"),
        sigs.get(doc_unrelated_a).expect("sig unrelated"),
    )
    .expect("unrelated jaccard");
    assert_lt!(j_unrelated, 0.2);

    // Out-of-bounds global_doc_idx fails closed.
    assert!(fetch_signatures(&located, &[999]).await.is_err());
}
