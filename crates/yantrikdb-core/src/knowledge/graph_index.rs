//! In-memory graph adjacency index for fast entity-augmented recall.
//!
//! Replaces per-query SQL lookups with O(1) adjacency list lookups.
//! Built from SQLite on engine init, maintained incrementally on mutations.

use std::collections::{HashMap, HashSet, VecDeque};

use rusqlite::Connection;

use crate::error::Result;
use crate::graph;

/// In-memory graph index using adjacency lists.
pub struct GraphIndex {
    // Entity name <-> integer ID mapping
    entity_to_id: HashMap<String, u32>,
    id_to_entity: Vec<String>,

    // Adjacency list: entity_id -> [(neighbor_id, weight)]
    adjacency: Vec<Vec<(u32, f32)>>,

    // Bidirectional memory-entity linkage
    memory_to_entities: HashMap<String, Vec<u32>>,
    entity_to_memories: Vec<Vec<String>>,

    // Cached entity metadata
    entity_types: Vec<String>,
    mention_counts: Vec<u32>,

    // Entity-name index (2026-12 perf plan, item 5). Each name is tokenized
    // ONCE, when it is minted, and indexed by its first token. Matching a
    // text against every known entity then costs one hash probe per text
    // token instead of a re-tokenization of every entity name: the write
    // path did that per record (47,130 names at 20,000 records; batch
    // ingest fell from 264 to 9.5 records/s as the store grew) and recall
    // did it up to three times per query.
    entity_tokens: Vec<Vec<String>>,
    by_first_token: HashMap<String, Vec<u32>>,
}

impl GraphIndex {
    /// Create an empty graph index.
    pub fn new() -> Self {
        Self {
            entity_to_id: HashMap::new(),
            id_to_entity: Vec::new(),
            adjacency: Vec::new(),
            memory_to_entities: HashMap::new(),
            entity_to_memories: Vec::new(),
            entity_types: Vec::new(),
            mention_counts: Vec::new(),
            entity_tokens: Vec::new(),
            by_first_token: HashMap::new(),
        }
    }

    /// Build the graph index from SQLite tables (entities, edges, memory_entities).
    ///
    /// **C5b alias fold:** every name is canonicalized through
    /// `entity_aliases` before insertion, so a phantom possessive entity
    /// (`Pranab's`, 748 stranded mentions in the production census) folds
    /// into its canonical — mention counts merge, edges and memory links
    /// repoint, and the canonical row's type wins (the phantom's type was
    /// a misparse artifact). The fold is a READ-TIME projection: persisted
    /// rows are untouched, so deleting the alias rows reverses it.
    pub fn build_from_db(conn: &Connection) -> Result<Self> {
        let mut idx = Self::new();

        // Aliases first — the fold map for everything below. Tolerate a
        // missing table (pre-V15 databases) as "no aliases".
        let alias_map: HashMap<String, String> = conn
            .prepare("SELECT alias, canonical_name FROM entity_aliases")
            .and_then(|mut stmt| {
                stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                    .collect::<std::result::Result<HashMap<_, _>, _>>()
            })
            .unwrap_or_default();
        let canon = |name: &str| -> String {
            alias_map
                .get(name)
                .cloned()
                .unwrap_or_else(|| name.to_string())
        };

        // PHANTOM SUPPRESSION. A store written by an older engine holds
        // entities today's extractor would never mint: `AT` (10 mentions in a
        // live store), `June`, `REAL ESTATE TAX ANALYSIS`, `USER MUST UPDATE
        // MCP CONFIG`. A stopword or heading node connects everything to
        // everything, so graph proximity stops being evidence — measured, a
        // real-estate tax memo was returned for "encryption at rest and key
        // rotation", joined via anchor `AT`.
        //
        // Healed at LOAD rather than by a destructive migration, matching the
        // C5b alias fold above: persisted rows are untouched, so reverting the
        // rules restores the previous behaviour exactly, and a store heals by
        // being opened.
        //
        // Entities a caller deliberately created through `relate()` are
        // exempt. `claims.extractor` is the only provenance we have —
        // `'manual'` is what `relate()` writes — so an explicit relation
        // protects its endpoints even if they look like prose. Tolerate a
        // missing table as "nothing protected". A UUID-shaped name is the
        // exception (#322): relate() takes record ids as endpoints, so the
        // manual protection would otherwise keep exactly the ids this
        // predicate exists to suppress.
        let protected: HashSet<String> = conn
            .prepare(
                "SELECT src FROM claims WHERE extractor = 'manual' \
                 UNION SELECT dst FROM claims WHERE extractor = 'manual'",
            )
            .and_then(|mut stmt| {
                stmt.query_map([], |row| row.get::<_, String>(0))?
                    .collect::<std::result::Result<HashSet<_>, _>>()
            })
            .unwrap_or_default();
        let suppressed = |name: &str| -> bool {
            crate::graph::is_rejected_entity_name(name)
                && (!protected.contains(name) || crate::graph::is_uuid_shaped(name))
        };

        // Load entities: canonical (non-aliased) rows first so their type
        // and identity are established, then fold aliased rows in — their
        // mentions merge additively, their type is discarded.
        let mut stmt = conn.prepare("SELECT name, entity_type, mention_count FROM entities")?;
        let entities: Vec<(String, String, u32)> = stmt
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get::<_, i64>(2)? as u32))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (name, etype, mc) in &entities {
            if !alias_map.contains_key(name) && !suppressed(name) {
                idx.ensure_entity(name, etype, *mc);
            }
        }
        for (name, _etype, mc) in &entities {
            if alias_map.contains_key(name) {
                let target = canon(name);
                idx.ensure_entity(&target, "unknown", 0);
                let id = idx.entity_to_id[&target] as usize;
                idx.mention_counts[id] += *mc;
            }
        }

        // Load non-tombstoned edges (folded through aliases)
        let mut stmt = conn.prepare("SELECT src, dst, weight FROM edges WHERE tombstoned = 0")?;
        let edges: Vec<(String, String, f32)> = stmt
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get::<_, f64>(2)? as f32))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (src, dst, weight) in &edges {
            let src = canon(src);
            let dst = canon(dst);
            // An edge would otherwise resurrect a suppressed node, because
            // ensure_entity mints entities the entities table never held.
            // Dropping the whole edge is right: an edge to a phantom is not
            // half-valid, it is the bridge that made graph proximity
            // meaningless in the first place.
            if suppressed(&src) || suppressed(&dst) {
                continue;
            }
            // Ensure both entities exist (edges may reference entities not yet in entities table)
            idx.ensure_entity(&src, "unknown", 0);
            idx.ensure_entity(&dst, "unknown", 0);
            let src_id = idx.entity_to_id[&src];
            let dst_id = idx.entity_to_id[&dst];
            // Bidirectional
            idx.adjacency[src_id as usize].push((dst_id, *weight));
            idx.adjacency[dst_id as usize].push((src_id, *weight));
        }

        // Load memory-entity links (folded through aliases, deduped so a
        // record linked to both `Pranab` and `Pranab's` counts once)
        let mut stmt = conn.prepare("SELECT memory_rid, entity_name FROM memory_entities")?;
        let links: Vec<(String, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (rid, entity_name) in &links {
            let entity_name = canon(entity_name);
            if let Some(&eid) = idx.entity_to_id.get(&entity_name) {
                let mems = idx.memory_to_entities.entry(rid.clone()).or_default();
                if !mems.contains(&eid) {
                    mems.push(eid);
                    idx.entity_to_memories[eid as usize].push(rid.clone());
                }
            }
        }

        Ok(idx)
    }

    // ── Entity management ──

    /// Ensure an entity exists in the index, returning its ID.
    fn ensure_entity(&mut self, name: &str, entity_type: &str, mention_count: u32) -> u32 {
        if let Some(&id) = self.entity_to_id.get(name) {
            return id;
        }
        let id = self.id_to_entity.len() as u32;
        self.entity_to_id.insert(name.to_string(), id);
        self.id_to_entity.push(name.to_string());
        self.adjacency.push(Vec::new());
        self.entity_to_memories.push(Vec::new());
        self.entity_types.push(entity_type.to_string());
        self.mention_counts.push(mention_count);
        // Same tokenizer as `graph::entity_matches_text`, so the index
        // matches exactly what the scan matched. A name with no tokens
        // never matched and is not indexed.
        let tokens = graph::tokenize(name);
        if let Some(first) = tokens.first() {
            self.by_first_token
                .entry(first.clone())
                .or_default()
                .push(id);
        }
        self.entity_tokens.push(tokens);
        id
    }

    /// Ids of every entity whose name occurs as whole word(s) in
    /// `text_tokens` (the output of `graph::tokenize`), ascending and
    /// deduplicated. The same predicate as `graph::entity_matches_text`
    /// applied to every entity, found through the first-token index: a
    /// single-token name matches an equal token, a multi-token name a
    /// contiguous run of equal tokens starting at a token equal to its
    /// first.
    fn matching_entity_ids(&self, text_tokens: &[String]) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        for (pos, tok) in text_tokens.iter().enumerate() {
            let Some(candidates) = self.by_first_token.get(tok.as_str()) else {
                continue;
            };
            for &id in candidates {
                let name_tokens = &self.entity_tokens[id as usize];
                let end = pos + name_tokens.len();
                if end <= text_tokens.len() && text_tokens[pos..end] == name_tokens[..] {
                    ids.push(id);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Names of every known entity that occurs in `text_tokens`, in entity
    /// id order. Replaces `all_entity_names()` + `entity_matches_text` on
    /// the write paths (record batch, materializer), which re-tokenized
    /// every known name for every record.
    pub fn known_entities_in(&self, text_tokens: &[String]) -> Vec<String> {
        self.matching_entity_ids(text_tokens)
            .into_iter()
            .map(|id| self.id_to_entity[id as usize].clone())
            .collect()
    }

    /// Return all known entity names.
    pub fn all_entity_names(&self) -> Vec<String> {
        let named = self.id_to_entity.iter().filter(|name| !name.is_empty());
        named.cloned().collect()
    }

    /// Add or update an entity (called from relate()).
    pub fn add_entity(&mut self, name: &str, entity_type: &str) {
        if let Some(&id) = self.entity_to_id.get(name) {
            // Update mention count
            self.mention_counts[id as usize] += 1;
            // Upgrade type if currently unknown
            if self.entity_types[id as usize] == "unknown" && entity_type != "unknown" {
                self.entity_types[id as usize] = entity_type.to_string();
            }
        } else {
            self.ensure_entity(name, entity_type, 1);
        }
    }

    /// Add an edge (called from relate()). Bidirectional.
    pub fn add_edge(&mut self, src: &str, dst: &str, weight: f32) {
        let src_id = self.ensure_entity(src, "unknown", 0);
        let dst_id = self.ensure_entity(dst, "unknown", 0);

        // Remove existing edge if any (upsert semantics)
        self.adjacency[src_id as usize].retain(|&(n, _)| n != dst_id);
        self.adjacency[dst_id as usize].retain(|&(n, _)| n != src_id);

        // Add new edge
        self.adjacency[src_id as usize].push((dst_id, weight));
        self.adjacency[dst_id as usize].push((src_id, weight));
    }

    /// Link a memory to an entity (called from link_memory_entity()).
    pub fn link_memory(&mut self, rid: &str, entity_name: &str) {
        let eid = self.ensure_entity(entity_name, "unknown", 0);

        // The two maps are always written together, so one look answers for
        // both. The entity's own list can hold most of the store's records:
        // searching it for every link made linking quadratic (#466).
        let entities = self.memory_to_entities.entry(rid.to_string()).or_default();
        if !entities.contains(&eid) {
            entities.push(eid);
            self.entity_to_memories[eid as usize].push(rid.to_string());
        }
    }

    /// Unlink all entities from a memory (called from forget()).
    pub fn unlink_memory(&mut self, rid: &str) {
        if let Some(entity_ids) = self.memory_to_entities.remove(rid) {
            for eid in entity_ids {
                self.entity_to_memories[eid as usize].retain(|r| r != rid);
            }
        }
    }

    /// Drop an entity and everything that points at it. Its id is not used
    /// again; an entity of the same name gets a new one.
    pub fn remove_entity(&mut self, name: &str) {
        let Some(id) = self.entity_to_id.remove(name) else {
            return;
        };
        let at = id as usize;
        for (neighbor, _) in std::mem::take(&mut self.adjacency[at]) {
            self.adjacency[neighbor as usize].retain(|&(n, _)| n != id);
        }
        for rid in std::mem::take(&mut self.entity_to_memories[at]) {
            if let Some(entities) = self.memory_to_entities.get_mut(&rid) {
                entities.retain(|&e| e != id);
            }
        }
        if let Some(first) = std::mem::take(&mut self.entity_tokens[at]).first() {
            if let Some(ids) = self.by_first_token.get_mut(first) {
                ids.retain(|&i| i != id);
                if ids.is_empty() {
                    self.by_first_token.remove(first);
                }
            }
        }
        self.id_to_entity[at].clear();
        self.entity_types[at].clear();
        self.mention_counts[at] = 0;
    }

    // ── Query methods (replace SQL in recall()) ──

    /// Get neighbors of an entity by ID. O(1).
    pub fn neighbors(&self, entity_id: u32) -> &[(u32, f32)] {
        &self.adjacency[entity_id as usize]
    }

    /// BFS expansion from seed entity names. Pure in-memory.
    /// Returns (entity_name, hops_from_seed, cumulative_edge_weight).
    pub fn expand_bfs(
        &self,
        seeds: &[&str],
        max_hops: u8,
        max_entities: usize,
    ) -> Vec<(String, u8, f64)> {
        let mut result: Vec<(String, u8, f64)> = Vec::new();
        let mut visited: HashMap<u32, (u8, f64)> = HashMap::new();
        let mut frontier: VecDeque<(u32, u8, f64)> = VecDeque::new();

        for seed in seeds {
            if let Some(&id) = self.entity_to_id.get(*seed) {
                if !visited.contains_key(&id) {
                    visited.insert(id, (0, 1.0));
                    result.push((seed.to_string(), 0, 1.0));
                    frontier.push_back((id, 0, 1.0));
                }
            }
        }

        while let Some((entity_id, hops, weight)) = frontier.pop_front() {
            if hops >= max_hops || result.len() >= max_entities {
                break;
            }

            for &(neighbor_id, edge_weight) in self.neighbors(entity_id) {
                if visited.contains_key(&neighbor_id) {
                    continue;
                }
                if result.len() >= max_entities {
                    break;
                }
                let cumulative = weight * edge_weight as f64;
                let next_hops = hops + 1;
                visited.insert(neighbor_id, (next_hops, cumulative));
                result.push((
                    self.id_to_entity[neighbor_id as usize].clone(),
                    next_hops,
                    cumulative,
                ));
                if next_hops < max_hops {
                    frontier.push_back((neighbor_id, next_hops, cumulative));
                }
            }
        }

        result
    }

    /// Compute graph proximity for a memory given expanded entity set.
    /// Returns max(cumulative_weight / 2^hops) across linked entities.
    pub fn graph_proximity(
        &self,
        rid: &str,
        expanded_entities: &HashMap<String, (u8, f64)>,
    ) -> f64 {
        let Some(entity_ids) = self.memory_to_entities.get(rid) else {
            return 0.0;
        };
        let mut max_prox = 0.0f64;
        for &eid in entity_ids {
            let name = &self.id_to_entity[eid as usize];
            if let Some(&(hops, weight)) = expanded_entities.get(name) {
                // Sharper decay: 4^hops so 1-hop connections contribute much less
                // than direct (0-hop) connections. Prevents graph over-expansion
                // where high-importance memories leak in through distant neighbors.
                let prox = weight / f64::powf(4.0, hops as f64);
                if prox > max_prox {
                    max_prox = prox;
                }
            }
        }
        max_prox
    }

    /// Get entity names linked to a memory.
    pub fn entities_for_memory(&self, rid: &str) -> Vec<&str> {
        match self.memory_to_entities.get(rid) {
            Some(ids) => ids
                .iter()
                .map(|&id| self.id_to_entity[id as usize].as_str())
                .collect(),
            None => vec![],
        }
    }

    /// Get entity names for multiple memories (batch).
    pub fn entities_for_memories(&self, rids: &[&str]) -> Vec<String> {
        let mut result: HashSet<String> = HashSet::new();
        for rid in rids {
            if let Some(ids) = self.memory_to_entities.get(*rid) {
                for &id in ids {
                    result.insert(self.id_to_entity[id as usize].clone());
                }
            }
        }
        result.into_iter().collect()
    }

    /// Get all memory RIDs linked to any of the given entities.
    /// Fix (k), 2026-08-06 — the TWELFTH determinism source. This
    /// returned a `HashSet`, and the graph-only candidate lane iterated
    /// it into a tie-heavy rank sort feeding `.take(preselect_pool)`:
    /// per-instance hash seeding → per-open-random iteration order →
    /// stable sort preserved it through the ties → the truncation
    /// admitted a DIFFERENT SUBSET of an entity's memories per open
    /// (capture: identical hnsw pools, candidate sets differing only in
    /// `graph-connected via Jack` rows, 10/10 bursts). The audit rule
    /// fixes (e)/(f) wrote — any candidate stream feeding a truncation
    /// or tie band carries a total order — applied at the SOURCE so
    /// every consumer inherits it, instead of at one call site per
    /// lane copy.
    pub fn memories_for_entities(&self, entity_names: &[&str]) -> Vec<String> {
        let mut result: HashSet<String> = HashSet::new();
        for name in entity_names {
            if let Some(&eid) = self.entity_to_id.get(*name) {
                for rid in &self.entity_to_memories[eid as usize] {
                    result.insert(rid.clone());
                }
            }
        }
        let mut result: Vec<String> = result.into_iter().collect();
        result.sort_unstable();
        result
    }

    /// Find entities matching query text tokens (replaces full entity table scan).
    /// Returns (name, entity_type, mention_count).
    /// Results are in entity id order, as the full scan this replaced
    /// returned them; lookups go through the first-token index.
    pub fn entity_matches_query(&self, tokens: &[String]) -> Vec<(String, String, u32)> {
        self.matching_entity_ids(tokens)
            .into_iter()
            .map(|id| {
                let i = id as usize;
                (
                    self.id_to_entity[i].clone(),
                    self.entity_types[i].clone(),
                    self.mention_counts[i],
                )
            })
            .collect()
    }

    /// Get the type of a single entity by name. O(1).
    pub fn entity_type(&self, name: &str) -> Option<&str> {
        self.entity_to_id
            .get(name)
            .map(|&id| self.entity_types[id as usize].as_str())
    }

    /// Get all entity names of a given type (e.g., "person", "tech").
    pub fn entities_by_type(&self, entity_type: &str) -> Vec<String> {
        self.entity_types
            .iter()
            .enumerate()
            .filter(|(_, t)| t.as_str() == entity_type)
            .map(|(i, _)| self.id_to_entity[i].clone())
            .collect()
    }

    /// Number of entities in the index.
    pub fn entity_count(&self) -> usize {
        self.entity_to_id.len()
    }

    /// Number of directed edge entries (each undirected edge counted twice).
    pub fn edge_count(&self) -> usize {
        self.adjacency.iter().map(|adj| adj.len()).sum::<usize>() / 2
    }

    /// Number of memory-entity links.
    pub fn link_count(&self) -> usize {
        self.memory_to_entities.values().map(|v| v.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::YantrikDB;

    fn setup_db() -> YantrikDB {
        let db = YantrikDB::new(":memory:", 4).unwrap();
        db.relate("Alice", "Bob", "knows", 1.0).unwrap();
        db.relate("Bob", "Charlie", "knows", 0.8).unwrap();
        db.relate("Alice", "ProjectX", "works_on", 1.0).unwrap();
        db.relate("Dave", "ProjectX", "works_on", 0.9).unwrap();

        let emb = vec![1.0f32, 0.0, 0.0, 0.0];
        let r1 = db
            .record(
                "Alice discussed the plan",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let r2 = db
            .record(
                "Bob reviewed the code",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();
        let r3 = db
            .record(
                "Charlie deployed to production",
                "episodic",
                0.5,
                0.0,
                604800.0,
                &serde_json::json!({}),
                &emb,
                "default",
                0.8,
                "general",
                "user",
                None,
            )
            .unwrap();

        db.link_memory_entity(&r1, "Alice").unwrap();
        db.link_memory_entity(&r1, "ProjectX").unwrap();
        db.link_memory_entity(&r2, "Bob").unwrap();
        db.link_memory_entity(&r3, "Charlie").unwrap();

        db
    }

    #[test]
    fn test_build_from_empty_db() {
        let db = YantrikDB::new(":memory:", 4).unwrap();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        assert_eq!(idx.entity_count(), 0);
        assert_eq!(idx.edge_count(), 0);
        assert_eq!(idx.link_count(), 0);
    }

    #[test]
    fn test_build_from_populated_db() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        // 4 edges: Alice-Bob, Bob-Charlie, Alice-ProjectX, Dave-ProjectX
        assert_eq!(idx.edge_count(), 4);
        // 5 entities: Alice, Bob, Charlie, ProjectX, Dave
        assert_eq!(idx.entity_count(), 5);
        // 4 memory-entity links: Alice+ProjectX for r1, Bob for r2, Charlie for r3
        assert_eq!(idx.link_count(), 4);
    }

    #[test]
    fn test_expand_bfs_1hop() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        let expanded = idx.expand_bfs(&["Alice"], 1, 30);
        let names: HashSet<String> = expanded.iter().map(|(n, _, _)| n.clone()).collect();
        assert!(names.contains("Alice"));
        assert!(names.contains("Bob"));
        assert!(names.contains("ProjectX"));
        assert!(!names.contains("Charlie")); // 2 hops away
    }

    #[test]
    fn test_expand_bfs_2hop() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        let expanded = idx.expand_bfs(&["Alice"], 2, 30);
        let names: HashSet<String> = expanded.iter().map(|(n, _, _)| n.clone()).collect();
        assert!(names.contains("Charlie"));
        assert!(names.contains("Dave"));
    }

    #[test]
    fn test_expand_bfs_budget_limit() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        let expanded = idx.expand_bfs(&["Alice"], 2, 3);
        assert!(expanded.len() <= 3);
    }

    #[test]
    fn test_expand_bfs_matches_sql() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();

        let sql_result = graph::expand_entities_nhop(&*db.conn(), &["Alice"], 1, 20).unwrap();
        let idx_result = idx.expand_bfs(&["Alice"], 1, 20);

        let sql_names: HashSet<String> = sql_result.iter().map(|(n, _, _)| n.clone()).collect();
        let idx_names: HashSet<String> = idx_result.iter().map(|(n, _, _)| n.clone()).collect();
        assert_eq!(sql_names, idx_names);
    }

    #[test]
    fn test_graph_proximity() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();

        let rid: String = db
            .conn()
            .query_row(
                "SELECT rid FROM memories ORDER BY created_at LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();

        let mut expanded = HashMap::new();
        expanded.insert("Alice".to_string(), (0u8, 1.0f64));
        expanded.insert("ProjectX".to_string(), (1u8, 1.0f64));

        let prox = idx.graph_proximity(&rid, &expanded);
        assert!((prox - 1.0).abs() < 1e-10); // Alice is seed (hops=0)
    }

    #[test]
    fn test_graph_proximity_matches_sql() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();

        let rid: String = db
            .conn()
            .query_row(
                "SELECT rid FROM memories ORDER BY created_at LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();

        let expanded = graph::expand_entities_nhop(&*db.conn(), &["Alice"], 1, 20).unwrap();
        let expanded_map: HashMap<String, (u8, f64)> = expanded
            .iter()
            .map(|(n, h, w)| (n.clone(), (*h, *w)))
            .collect();

        let sql_prox = graph::graph_proximity(&*db.conn(), &rid, &expanded_map).unwrap();
        let idx_prox = idx.graph_proximity(&rid, &expanded_map);
        assert!((sql_prox - idx_prox).abs() < 1e-10);
    }

    #[test]
    fn test_entities_for_memories() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();

        let rid: String = db
            .conn()
            .query_row(
                "SELECT rid FROM memories ORDER BY created_at LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();

        let entities = idx.entities_for_memories(&[&rid]);
        assert!(entities.contains(&"Alice".to_string()));
        assert!(entities.contains(&"ProjectX".to_string()));
    }

    #[test]
    fn test_memories_for_entities() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        let rids = idx.memories_for_entities(&["Alice"]);
        assert_eq!(rids.len(), 1);
    }

    #[test]
    fn test_entity_matches_query() {
        let db = setup_db();
        let idx = GraphIndex::build_from_db(&*db.conn()).unwrap();

        let tokens = graph::tokenize("What did Alice say about ProjectX?");
        let matches = idx.entity_matches_query(&tokens);
        let names: HashSet<String> = matches.iter().map(|(n, _, _)| n.clone()).collect();
        assert!(names.contains("Alice"));
        assert!(names.contains("ProjectX"));
        assert!(!names.contains("Bob"));
    }

    #[test]
    fn test_incremental_add_edge() {
        let mut idx = GraphIndex::new();
        idx.add_edge("X", "Y", 0.9);
        assert_eq!(idx.entity_count(), 2);
        assert_eq!(idx.edge_count(), 1);

        // Verify bidirectional
        let x_id = idx.entity_to_id["X"];
        let y_id = idx.entity_to_id["Y"];
        assert!(idx.neighbors(x_id).iter().any(|&(n, _)| n == y_id));
        assert!(idx.neighbors(y_id).iter().any(|&(n, _)| n == x_id));
    }

    #[test]
    fn test_incremental_upsert_edge() {
        let mut idx = GraphIndex::new();
        idx.add_edge("X", "Y", 0.5);
        idx.add_edge("X", "Y", 0.9); // upsert
        assert_eq!(idx.edge_count(), 1); // still 1 edge

        let x_id = idx.entity_to_id["X"];
        let y_id = idx.entity_to_id["Y"];
        let w = idx
            .neighbors(x_id)
            .iter()
            .find(|&&(n, _)| n == y_id)
            .unwrap()
            .1;
        assert!((w - 0.9).abs() < 1e-6);
    }

    #[test]
    fn test_incremental_link_memory() {
        let mut idx = GraphIndex::new();
        idx.add_entity("Alice", "person");
        idx.link_memory("mem1", "Alice");
        assert_eq!(idx.link_count(), 1);

        let entities = idx.entities_for_memory("mem1");
        assert_eq!(entities, vec!["Alice"]);

        let rids = idx.memories_for_entities(&["Alice"]);
        assert!(rids.iter().any(|r| r == "mem1"));
    }

    #[test]
    fn memories_for_entities_is_deterministic_across_instances() {
        // Fix (k) contract pin: the graph-only candidate stream feeds a
        // rank-and-truncate, so its order must be identical across
        // independently built instances — a HashSet return here is how
        // the twelfth determinism source happened.
        let build = || {
            let mut idx = GraphIndex::new();
            idx.add_entity("Jack", "person");
            for i in 0..40 {
                idx.link_memory(&format!("mem-{i:02}"), "Jack");
            }
            idx.memories_for_entities(&["Jack"])
        };
        let (a, b) = (build(), build());
        assert_eq!(a, b, "order must not depend on per-instance hash state");
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(a, sorted, "contract: rid-ascending total order");
    }

    #[test]
    fn test_unlink_memory() {
        let mut idx = GraphIndex::new();
        idx.add_entity("Alice", "person");
        idx.add_entity("Bob", "person");
        idx.link_memory("mem1", "Alice");
        idx.link_memory("mem1", "Bob");
        assert_eq!(idx.link_count(), 2);

        idx.unlink_memory("mem1");
        assert_eq!(idx.link_count(), 0);
        assert!(idx.entities_for_memory("mem1").is_empty());
        assert!(idx.memories_for_entities(&["Alice"]).is_empty());
    }

    #[test]
    fn test_entities_by_type() {
        // Test with manually typed entities (deterministic)
        let mut idx = GraphIndex::new();
        idx.add_entity("Alice", "person");
        idx.add_entity("Bob", "person");
        idx.add_entity("FAISS", "tech");
        idx.add_entity("ProjectX", "project");

        let persons = idx.entities_by_type("person");
        assert_eq!(persons.len(), 2);
        assert!(persons.contains(&"Alice".to_string()));
        assert!(persons.contains(&"Bob".to_string()));

        let techs = idx.entities_by_type("tech");
        assert_eq!(techs.len(), 1);
        assert!(techs.contains(&"FAISS".to_string()));

        let empty = idx.entities_by_type("nonexistent");
        assert!(empty.is_empty());
    }

    #[test]
    fn test_idempotent_link() {
        let mut idx = GraphIndex::new();
        idx.add_entity("Alice", "person");
        idx.link_memory("mem1", "Alice");
        idx.link_memory("mem1", "Alice"); // duplicate
        assert_eq!(idx.link_count(), 1); // still 1
    }
}

#[cfg(test)]
mod phantom_suppression_tests {
    use super::*;
    use rusqlite::params;

    fn db_with_entities(rows: &[(&str, &str)], claims: &[(&str, &str, &str)]) -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE entities (name TEXT PRIMARY KEY, entity_type TEXT, \
                 first_seen REAL, last_seen REAL, mention_count INTEGER, metadata TEXT);
             CREATE TABLE edges (src TEXT, dst TEXT, weight REAL, tombstoned INTEGER DEFAULT 0);
             CREATE TABLE memory_entities (memory_rid TEXT, entity_name TEXT);
             CREATE TABLE claims (src TEXT, dst TEXT, extractor TEXT);",
        )
        .unwrap();
        for (name, etype) in rows {
            conn.execute(
                "INSERT INTO entities (name, entity_type, first_seen, last_seen, mention_count) \
                 VALUES (?1, ?2, 0.0, 0.0, 5)",
                params![name, etype],
            )
            .unwrap();
        }
        for (src, dst, extractor) in claims {
            conn.execute(
                "INSERT INTO claims (src, dst, extractor) VALUES (?1, ?2, ?3)",
                params![src, dst, extractor],
            )
            .unwrap();
        }
        conn
    }

    /// The live census, as a test: these were real nodes in a production store.
    #[test]
    fn phantom_entities_are_not_loaded() {
        let conn = db_with_entities(
            &[
                ("AT", "tech"),
                ("June", "unknown"),
                ("REAL ESTATE TAX ANALYSIS", "tech"),
                ("USER MUST UPDATE MCP CONFIG", "tech"),
                ("Alice Chen", "person"),
                ("NASA", "org"),
            ],
            &[],
        );
        let idx = GraphIndex::build_from_db(&conn).unwrap();
        for phantom in [
            "AT",
            "June",
            "REAL ESTATE TAX ANALYSIS",
            "USER MUST UPDATE MCP CONFIG",
        ] {
            assert!(
                !idx.entity_to_id.contains_key(phantom),
                "phantom {phantom:?} was loaded into the index"
            );
        }
        for real in ["Alice Chen", "NASA"] {
            assert!(
                idx.entity_to_id.contains_key(real),
                "real entity {real:?} was suppressed"
            );
        }
    }

    /// Provenance beats the heuristic. If a caller deliberately related a name,
    /// it stays — the rules describe what the EXTRACTOR should mint, not what a
    /// user is allowed to assert.
    #[test]
    fn explicitly_related_names_are_protected() {
        let conn = db_with_entities(
            &[("AT", "tech"), ("Alice Chen", "person")],
            &[("AT", "Alice Chen", "manual")],
        );
        let idx = GraphIndex::build_from_db(&conn).unwrap();
        assert!(
            idx.entity_to_id.contains_key("AT"),
            "an explicitly related name must survive suppression"
        );
    }

    /// A heuristic claim does NOT protect — otherwise auto-relate would
    /// immunise every phantom it ever touched, which is most of them.
    #[test]
    fn heuristic_claims_do_not_protect() {
        let conn = db_with_entities(
            &[("AT", "tech"), ("Alice Chen", "person")],
            &[("AT", "Alice Chen", "heuristic_v1")],
        );
        let idx = GraphIndex::build_from_db(&conn).unwrap();
        assert!(
            !idx.entity_to_id.contains_key("AT"),
            "a heuristic claim must not protect a phantom"
        );
    }
}

#[cfg(test)]
mod entity_name_index_tests {
    use super::*;

    /// Item 5 (2026-12 perf plan): the entity-name index must match exactly
    /// what the full scan matched — `graph::entity_matches_text` over every
    /// known name, in entity id order — on names that stress the tokenizer:
    /// multi-token, apostrophes, Unicode case, names that tokenize alike,
    /// names that tokenize to nothing, a name that is a prefix of another,
    /// and repeated tokens in the text.
    #[test]
    fn entity_name_index_matches_the_full_scan() {
        use rand::{rngs::SmallRng, Rng, SeedableRng};
        let names = [
            "Alice",
            "alice",
            "Bob Smith",
            "Bob",
            "Smith Bob",
            "O'Brien",
            "o brien",
            "New York City",
            "New York",
            "York",
            "Ünïcode Straße",
            "ÉCOLE",
            "!!!",
            "",
            "C++",
            "c",
            "data set data",
            "set",
            "Pranab's",
            "pranab",
            "x1 y2",
            "Taylor",
        ];
        let mut idx = GraphIndex::new();
        for (i, n) in names.iter().enumerate() {
            idx.add_entity(n, if i % 3 == 0 { "person" } else { "unknown" });
        }
        let scan = |tokens: &[String]| -> Vec<(String, String, u32)> {
            let mut out = Vec::new();
            for (i, name) in idx.id_to_entity.iter().enumerate() {
                if graph::entity_matches_text(name, tokens) {
                    out.push((
                        name.clone(),
                        idx.entity_types[i].clone(),
                        idx.mention_counts[i],
                    ));
                }
            }
            out
        };

        let fixed = [
            "Alice met Bob Smith in New York City",
            "o'brien and O BRIEN",
            "smith bob smith bob",
            "Taylor's report about Pranab's data set data set",
            "école ÜNÏCODE straße",
            "c++ and c and C",
            "york new york",
            "",
            "!!! ???",
            "x1 y2 x1",
        ];
        for t in fixed {
            let tokens = graph::tokenize(t);
            assert_eq!(idx.entity_matches_query(&tokens), scan(&tokens), "{t:?}");
            let names_only: Vec<String> = scan(&tokens).into_iter().map(|m| m.0).collect();
            assert_eq!(idx.known_entities_in(&tokens), names_only, "{t:?}");
        }

        // Random texts drawn from the names' own tokens plus noise.
        let mut vocab: Vec<String> = names.iter().flat_map(|n| graph::tokenize(n)).collect();
        vocab.extend(["the", "and", "noise", "smithy", "yorks"].map(String::from));
        let mut rng = SmallRng::seed_from_u64(5);
        for _ in 0..2_000 {
            let len = rng.gen_range(0..12);
            let tokens: Vec<String> = (0..len)
                .map(|_| vocab[rng.gen_range(0..vocab.len())].clone())
                .collect();
            assert_eq!(
                idx.entity_matches_query(&tokens),
                scan(&tokens),
                "{tokens:?}"
            );
        }
    }

    /// The index is maintained wherever entities are minted: on load from
    /// SQLite, by relate() edges, and by memory links.
    #[test]
    fn entity_name_index_covers_every_minting_path() {
        let db = crate::YantrikDB::new(":memory:", 4).unwrap();
        db.relate("Charlie", "Dave", "knows", 1.0).unwrap();
        db.relate("Dave", "ProjectX", "works_on", 0.9).unwrap();
        let mut idx = GraphIndex::build_from_db(&*db.conn()).unwrap();
        let toks = graph::tokenize("Charlie and Dave work on ProjectX");
        let got: Vec<String> = idx.known_entities_in(&toks);
        for want in ["Charlie", "ProjectX", "Dave"] {
            assert!(got.iter().any(|g| g == want), "{want} from load: {got:?}");
        }
        idx.add_edge("Zed Two", "Yara", 1.0);
        idx.link_memory("rid-x", "Quinn Fox");
        let toks = graph::tokenize("zed two met yara and quinn fox");
        let got = idx.known_entities_in(&toks);
        assert_eq!(got, vec!["Zed Two", "Yara", "Quinn Fox"]);
    }
}
