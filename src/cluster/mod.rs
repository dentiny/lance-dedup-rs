//! Lazy metadata projection, Union-Find clustering, winner election, and `u16` non-transitive
//! rescue over Lance MinHash LSH indexes.

pub mod engine;
pub mod metadata;
pub mod rescue;

pub use engine::{
    cluster_minhash_index, cluster_minhash_index_with_policy, ClusterEngineStats, ClusterResult,
};
pub use metadata::{project_candidate_metadata, ProjectionSpec};
pub use rescue::{resolve_cluster_u16, ClusterResolutionStats};
