use rusqlite::params;

use crate::hlc::HLCTimestamp;
use crate::types::*;

use super::YantrikDB;

mod helpers;
use self::helpers::*;

mod alias_migration;
mod apply_order;
mod backpressure_lifecycle;
mod basics;
mod batch_capacity;
#[cfg(feature = "bundled-embedder")]
mod bound_extraction;
mod broken_links;
mod bundled_embedder;
mod chunking;
#[cfg(feature = "bundled-embedder")]
mod claim_chain_gate;
mod cognition_gates;
mod confidence_basis_columns;
mod conflict_links;
mod conflict_namespaces;
mod consolidate_cluster;
mod consolidation_namespace;
mod consolidation_opt_in;
mod corrections;
mod created_at;
mod digest_changes;
mod dimensions;
mod drafted_facts;
mod encryption;
mod fact_key_columns;
mod forget_reason;
mod merge_idempotency;
// 0.13.2: 'encrypted means encrypted', verified against the raw file
// bytes rather than against the engine's own claim.
mod encrypted_apply_paths;
#[cfg(feature = "bundled-embedder")]
mod encryption_canary;
#[cfg(feature = "bundled-embedder")]
mod entity_uuid_admission;
mod erase;
mod event_time_columns;
mod event_time_recall;
// The explain suite drives the full text path (record_text/
// recall_text_explained), which needs the bundled embedder — slim
// builds (--no-default-features) have no `with_default`.
mod belief_decay_semantics;
mod belief_lifecycle;
mod belief_propagation;
mod belief_propagation_identity;
mod evidence_identity_semantics;
#[cfg(feature = "bundled-embedder")]
mod explain;
mod idempotency;
mod importance_fallback;
mod index_rebuild;
mod inspect;
mod interactive_recall;
#[cfg(feature = "bundled-embedder")]
mod learned_templates;
mod learning_categories;
mod lock_wait;
mod maintenance_debt;
mod metamorphic;
mod migrations;
mod mobility_contest;
mod moves;
mod null_embedding;
mod person_filter;
mod phase25_dedup;
mod recall_confidence;
mod recall_graph;
mod reembed_router;
#[cfg(feature = "bundled-embedder")]
mod reextract_claims;
#[cfg(feature = "bundled-embedder")]
mod reextract_entities;
mod replication_api;
mod rerank;
mod ryw_visibility;
mod scan_namespace;
mod selective_match;
mod settle;
mod source_turn_columns;
mod sqlite_cache;
#[cfg(feature = "bundled-embedder")]
mod stated_claims;
mod stats_deadlock;
mod storage_fts;
mod sync_cursor;
mod synthesis_idempotency;
mod trace_entities;
mod wal_size_limit;
mod write_stats;
