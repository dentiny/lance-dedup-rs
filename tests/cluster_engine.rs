//! Integration tests for end-to-end MinHash LSH clustering, winner policies, multi-segment
//! deduplication, deletion-vector safety, hot-bucket handling, and `u16` non-transitive rescue.

use std::collections::HashMap;
use std::sync::Arc;

use corpus_dedup_core::DocId;
use corpus_dedup_fuzzy::HotBucketPolicy;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    ArrayRef, Float32Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt64Array,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::{CreateIndexBuilder, DatasetIndexExt};
use lance::Dataset;
use lance_core::utils::address::RowAddress;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;
use more_asserts::assert_gt;
use tempfile::tempdir;

use lance_dedup_rs::{
    cluster_minhash_index, locate_minhash_index, ClusterConfig, IndexConfig, WinnerConfig,
};

fn rich_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new("quality", DataType::Float32, false),
        Field::new("text_len", DataType::UInt64, false),
    ]))
}

fn build_rich_batch(rows: &[(i32, &str, f32)]) -> RecordBatch {
    let ids: Vec<i32> = rows.iter().map(|(id, _, _)| *id).collect();
    let texts: Vec<&str> = rows.iter().map(|(_, text, _)| *text).collect();
    let scores: Vec<f32> = rows.iter().map(|(_, _, score)| *score).collect();
    let lens: Vec<u64> = rows.iter().map(|(_, text, _)| text.len() as u64).collect();

    RecordBatch::try_new(
        rich_schema(),
        vec![
            Arc::new(Int32Array::from(ids)) as ArrayRef,
            Arc::new(StringArray::from(texts)) as ArrayRef,
            Arc::new(Float32Array::from(scores)) as ArrayRef,
            Arc::new(UInt64Array::from(lens)) as ArrayRef,
        ],
    )
    .expect("build rich batch")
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

fn minhash_params(num_hashes: u32, num_bands: u32) -> ScalarIndexParams {
    ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh).with_params(&serde_json::json!({
        "num_hashes": num_hashes,
        "num_bands": num_bands,
        "shingle_size": 3,
    }))
}

#[tokio::test]
async fn cluster_supports_lowest_id_highest_quality_and_longest_doc_and_never_elects_deleted() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");

    // Cluster 1 (rows 0, 1, 2): near-duplicate web pages with varying quality and lengths.
    let short_doc = "apache arrow columnar memory format powers lance storage and fast analytics";
    let mid_doc =
        "apache arrow columnar memory format powers lance storage and fast analytics engine";
    let long_doc = "apache arrow columnar memory format powers lance storage and fast analytics engine with zero copy vectors";
    // Singleton (row 3): completely unrelated topic.
    let unique_doc = "photosynthesis converts sunlight water and carbon dioxide into glucose inside chloroplasts";

    let batch = build_rich_batch(&[
        (0, short_doc, 0.30),
        (1, mid_doc, 0.95),
        (2, long_doc, 0.70),
        (3, unique_doc, 0.50),
    ]);
    let mut dataset = write_batch(uri, batch, WriteMode::Create).await;
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            None,
            &minhash_params(64, 32),
            true,
        )
        .await
        .expect("create MinHash LSH index");

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate index");

    let addr_of = |offset: u32| DocId(u64::from(RowAddress::new_from_parts(0, offset)));

    // 1. LowestId: row 0 wins (zero main-table reads).
    let low_res = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::lowest_id(),
    )
    .await
    .expect("cluster LowestId");
    assert_eq!(low_res.stats.selected_docs, 2);
    assert_eq!(low_res.stats.duplicate_docs, 2);
    let low_by_id: HashMap<DocId, _> = low_res
        .decisions
        .iter()
        .map(|d| (d.doc_id, *d))
        .collect();
    assert!(!low_by_id[&addr_of(0)].is_duplicate);
    assert!(low_by_id[&addr_of(1)].is_duplicate);
    assert_eq!(low_by_id[&addr_of(1)].duplicate_of, Some(addr_of(0)));
    assert!(low_by_id[&addr_of(2)].is_duplicate);
    assert_eq!(low_by_id[&addr_of(2)].duplicate_of, Some(addr_of(0)));
    assert!(!low_by_id[&addr_of(3)].is_duplicate);

    // 2. HighestQuality: row 1 (score 0.95) wins.
    let qual_res = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster HighestQuality");
    let qual_by_id: HashMap<DocId, _> = qual_res
        .decisions
        .iter()
        .map(|d| (d.doc_id, *d))
        .collect();
    assert!(!qual_by_id[&addr_of(1)].is_duplicate);
    assert_eq!(qual_by_id[&addr_of(0)].duplicate_of, Some(addr_of(1)));
    assert_eq!(qual_by_id[&addr_of(2)].duplicate_of, Some(addr_of(1)));

    // 3. LongestDoc (both via text column and via precomputed text_len column): row 2 wins.
    for winner_cfg in [
        WinnerConfig::longest_doc(),
        WinnerConfig::longest_doc().with_text_len_column("text_len"),
    ] {
        let len_res =
            cluster_minhash_index(&dataset, &located, &ClusterConfig::new(), &winner_cfg)
                .await
                .expect("cluster LongestDoc");
        let len_by_id: HashMap<DocId, _> = len_res
            .decisions
            .iter()
            .map(|d| (d.doc_id, *d))
            .collect();
        assert!(!len_by_id[&addr_of(2)].is_duplicate);
        assert_eq!(len_by_id[&addr_of(0)].duplicate_of, Some(addr_of(2)));
        assert_eq!(len_by_id[&addr_of(1)].duplicate_of, Some(addr_of(2)));
    }

    // 4. Delete row 1 (the former HighestQuality winner): row 1 MUST NOT win or appear;
    //    row 2 (score 0.70) must win among surviving live docs {0, 2}.
    dataset.delete("id = 1").await.expect("delete highest quality doc");
    let located_after_del = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate after delete");
    let del_res = cluster_minhash_index(
        &dataset,
        &located_after_del,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster after delete");
    assert_eq!(del_res.decisions.len(), 3);
    assert_eq!(del_res.stats.deleted_indexed_docs, 1);
    assert_eq!(del_res.stats.selected_docs, 2);
    assert_eq!(del_res.stats.duplicate_docs, 1);

    let del_by_id: HashMap<DocId, _> = del_res
        .decisions
        .iter()
        .map(|d| (d.doc_id, *d))
        .collect();
    assert!(!del_by_id.contains_key(&addr_of(1)));
    assert!(!del_by_id[&addr_of(2)].is_duplicate);
    assert!(del_by_id[&addr_of(0)].is_duplicate);
    assert_eq!(del_by_id[&addr_of(0)].duplicate_of, Some(addr_of(2)));
    assert!(!del_by_id[&addr_of(3)].is_duplicate);
}

#[tokio::test]
async fn cluster_deduplicates_across_multiple_segments_and_supports_hot_bucket_skip() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");

    let dup = "distributed streaming merge combines sorted minhash lsh bands across lance segments";
    let unique_a = "renaissance florentine fresco techniques using wet lime plaster and mineral pigments";
    let unique_b = "deep ocean hydrothermal vent ecosystems powered by chemosynthetic sulfur bacteria";

    write_batch(uri, build_rich_batch(&[(0, dup, 0.2), (1, unique_a, 0.5)]), WriteMode::Create)
        .await;
    write_batch(uri, build_rich_batch(&[(2, dup, 0.9), (3, unique_b, 0.5)]), WriteMode::Append)
        .await;
    let mut dataset =
        write_batch(uri, build_rich_batch(&[(4, dup, 0.6)]), WriteMode::Append).await;

    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 3);

    let params = minhash_params(64, 16);
    let mut staged = Vec::with_capacity(fragments.len());
    for fragment in &fragments {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params)
                .name("text_minhash".to_string())
                .fragments(vec![fragment.id() as u32])
                .execute_uncommitted()
                .await
                .expect("build segment"),
        );
    }
    dataset
        .commit_existing_index_segments("text_minhash", "text", staged)
        .await
        .expect("commit 3 segments");

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate 3-segment index");
    assert_eq!(located.num_segments(), 3);

    // Force parallel DSU path via parallel_min_docs = 1.
    let res = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new().with_parallel_min_docs(1),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster across 3 segments");

    assert_eq!(res.stats.selected_docs, 3);
    assert_eq!(res.stats.duplicate_docs, 2);

    let winner_addr = DocId(u64::from(RowAddress::new_from_parts(1, 0)));
    let dup0_addr = DocId(u64::from(RowAddress::new_from_parts(0, 0)));
    let dup2_addr = DocId(u64::from(RowAddress::new_from_parts(2, 0)));
    let by_id: HashMap<DocId, _> = res.decisions.iter().map(|d| (d.doc_id, *d)).collect();

    assert!(!by_id[&winner_addr].is_duplicate);
    assert_eq!(by_id[&dup0_addr].duplicate_of, Some(winner_addr));
    assert_eq!(by_id[&dup2_addr].duplicate_of, Some(winner_addr));

    // HotBucketPolicy::Skip with max_bucket_size = 2 skips the 3-doc duplicate buckets.
    let skip_res = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new()
            .with_max_bucket_size(Some(2))
            .with_hot_bucket_policy(HotBucketPolicy::Skip),
        &WinnerConfig::lowest_id(),
    )
    .await
    .expect("cluster with HotBucketPolicy::Skip");
    assert_gt!(skip_res.stats.hot_buckets_hit, 0);
    assert_eq!(skip_res.stats.duplicate_docs, 0);
    assert_eq!(skip_res.stats.selected_docs, 5);
}

#[tokio::test]
async fn cluster_u16_non_transitive_rescue_breaks_real_a_b_c_chain() {
    let dir = tempdir().expect("tempdir");
    let uri = dir.path().to_str().expect("utf8 path");

    // Construct a transitive overlap chain where A and C share ZERO 3-shingles:
    // A = [t0..t24], B = [t10..t34] (overlaps both A and C), C = [t22..t46] (disjoint from A).
    let make_tokens = |start: usize, end: usize| -> String {
        (start..end)
            .map(|i| format!("tok{i:02}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let doc_a = make_tokens(0, 24);
    let doc_b = make_tokens(10, 34);
    let doc_c = make_tokens(22, 46);

    let batch = build_rich_batch(&[
        (0, &doc_a, 0.9),
        (1, &doc_b, 0.6),
        (2, &doc_c, 0.3),
    ]);
    let mut dataset = write_batch(uri, batch, WriteMode::Create).await;
    // Use 64 hashes / 64 bands (r = 1) so shared hashes reliably link A-B and B-C into one
    // connected component while u16 rescue verifies full 64-hash Jaccard against A.
    dataset
        .create_index(
            &["text"],
            IndexType::MinHashLsh,
            None,
            &minhash_params(64, 64),
            true,
        )
        .await
        .expect("create MinHash index");

    let located = locate_minhash_index(&dataset, &IndexConfig::new("text"))
        .await
        .expect("locate chain index");

    // Without rescue, A-B-C collapses into a single component (1 selected, 2 duplicates).
    let no_rescue = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new(),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster without rescue");
    assert_eq!(no_rescue.stats.multi_doc_components, 1);
    assert_eq!(no_rescue.stats.selected_docs, 1);
    assert_eq!(no_rescue.stats.duplicate_docs, 2);

    // With u16 non-transitive rescue at 0.20:
    // J(A, B) ≈ 0.375 >= 0.20 (B deduplicates against A),
    // J(A, C) = 0.000 < 0.20 (C is deterministically rescued as an independent representative).
    let rescued = cluster_minhash_index(
        &dataset,
        &located,
        &ClusterConfig::new().with_non_transitive_rescue(0.20),
        &WinnerConfig::highest_quality("quality"),
    )
    .await
    .expect("cluster with u16 rescue");

    assert_gt!(rescued.stats.rescued_docs, 0);
    let addr_a = DocId(u64::from(RowAddress::new_from_parts(0, 0)));
    let addr_c = DocId(u64::from(RowAddress::new_from_parts(0, 2)));
    let by_id: HashMap<DocId, _> = rescued.decisions.iter().map(|d| (d.doc_id, *d)).collect();
    assert!(!by_id[&addr_a].is_duplicate);
    assert!(!by_id[&addr_c].is_duplicate);
}
