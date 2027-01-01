//! #467: forgetting a memory removes its content, from every table, from the
//! file, and from other stores.
//!
//! The list of places in `engine/erase.rs` is not what is trusted here. These
//! tests write a word nobody else uses, use the memory in every way the engine
//! has, forget it, and look for the word in every column and in the raw bytes.

use super::*;
use crate::replication::{apply_ops, extract_ops_since, OplogEntry};
use crate::sync::sync_bidirectional;

/// Embeds from the text; different texts point in unrelated directions.
struct TextEmbedder;

impl crate::types::Embedder for TextEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        let hash = blake3::hash(text.as_bytes());
        let raw: Vec<f32> = hash.as_bytes()[..8]
            .iter()
            .map(|b| f32::from(*b) - 127.5)
            .collect();
        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        Ok(raw.iter().map(|x| x / norm).collect())
    }
    fn dim(&self) -> usize {
        8
    }
    fn fingerprint(&self) -> Option<String> {
        Some("sha256:text".to_string())
    }
    fn name(&self) -> Option<String> {
        Some("text".to_string())
    }
}

struct Store {
    db: YantrikDB,
    path: std::path::PathBuf,
    _dir: tempfile::TempDir,
}

impl std::ops::Deref for Store {
    type Target = YantrikDB;
    fn deref(&self) -> &YantrikDB {
        &self.db
    }
}

fn open(path: &std::path::Path, key: Option<&[u8; 32]>) -> YantrikDB {
    let path = path.to_str().unwrap();
    let mut db = match key {
        Some(key) => YantrikDB::new_encrypted(path, 8, key).unwrap(),
        None => YantrikDB::new(path, 8).unwrap(),
    };
    db.set_embedder(Box::new(TextEmbedder)).unwrap();
    db
}

fn store_with(key: Option<&[u8; 32]>) -> Store {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("store.db");
    Store {
        db: open(&path, key),
        path,
        _dir: dir,
    }
}

fn store() -> Store {
    store_with(None)
}

fn rec_with(db: &YantrikDB, text: &str, metadata: &serde_json::Value) -> String {
    db.record_text(
        text, "episodic", 0.9, 0.0, 604800.0, metadata, "default", 0.8, "general", "user", None,
    )
    .unwrap()
}

fn rec(db: &YantrikDB, text: &str) -> String {
    rec_with(db, text, &empty_meta())
}

fn settle(db: &YantrikDB) {
    for _ in 0..200 {
        if db.apply_pending_ops_once(500).unwrap() == 0 {
            return;
        }
    }
    panic!("extraction did not finish");
}

/// `table.column` for every column of every table that holds one of `words`,
/// in any case.
fn columns_with(db: &YantrikDB, words: &[&str]) -> Vec<String> {
    let conn = db.conn();
    let tables: Vec<String> = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let mut found = Vec::new();
    for table in tables {
        let columns: Vec<String> = conn
            .prepare(&format!("SELECT name FROM pragma_table_xinfo('{table}')"))
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        for column in columns {
            for word in words {
                let n: i64 = conn
                    .query_row(
                        &format!(
                            "SELECT COUNT(*) FROM \"{table}\" \
                             WHERE instr(lower(CAST(\"{column}\" AS TEXT)), ?1) > 0"
                        ),
                        [word.to_lowercase()],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);
                if n > 0 {
                    let kinds: String = match (&table[..], &column[..]) {
                        ("oplog", "payload") => conn
                            .query_row(
                                "SELECT group_concat(DISTINCT op_type) FROM oplog                                  WHERE instr(lower(payload), ?1) > 0",
                                [word.to_lowercase()],
                                |r| r.get(0),
                            )
                            .unwrap(),
                        _ => format!("{n} rows"),
                    };
                    found.push(format!("{table}.{column} ({word}, {kinds})"));
                }
            }
        }
    }
    found
}

/// How often the words are in the store's files. The search index leaves out
/// what a word shares with the one before it, so its tail is looked for too.
fn bytes_with(path: &std::path::Path, words: &[&str]) -> Vec<String> {
    let mut found = Vec::new();
    for suffix in ["", "-wal"] {
        let file = format!("{}{suffix}", path.to_str().unwrap());
        let Ok(bytes) = std::fs::read(&file) else {
            continue;
        };
        let bytes = bytes.to_ascii_lowercase();
        for word in words {
            let word = word.to_lowercase();
            for part in [&word[..], &word[2..]] {
                let n = bytes
                    .windows(part.len())
                    .filter(|w| *w == part.as_bytes())
                    .count();
                if n > 0 {
                    found.push(format!("db{suffix} ({part}, {n} times)"));
                }
            }
        }
    }
    found
}

fn assert_gone(store: &Store, words: &[&str]) {
    assert_eq!(columns_with(store, words), Vec::<String>::new());
    assert_eq!(bytes_with(&store.path, words), Vec::<String>::new());
}

fn all_ops(db: &YantrikDB) -> Vec<OplogEntry> {
    crate::replication::extract_ops_since_enc(
        &db.conn(),
        db.encryption(),
        None,
        None,
        None,
        100_000,
    )
    .unwrap()
}

/// Use memories in every way that copies their text somewhere, each with a
/// word of its own. Returns the words and the memories to forget.
fn use_everything(db: &YantrikDB) -> (Vec<&'static str>, Vec<String>) {
    let mut forget = Vec::new();

    // Text, metadata, extracted names, a named fact.
    forget.push(rec_with(
        db,
        "ZEBRAQUARTZ is my locker word. Quillonby Vance works at Praxidike Labs in Vostochny.",
        &serde_json::json!({"note": "METAXYLO", "kind": "fact", "fact_key": "home/keyxanthium"}),
    ));
    // Long enough for several vectors.
    forget.push(rec(
        db,
        &format!(
            "LONGTAILIUM {}",
            "The quarterly review covered warehouse throughput and staffing. ".repeat(200)
        ),
    ));
    // Corrected: the old text, the new one, the reason, names in both.
    let corrected = rec(
        db,
        "The door code is OLDVERSIUM. Ask Grumbolt Fenwickson about it.",
    );
    settle(db);
    db.correct(
        &corrected,
        Some("The door code is NEWVERSIUM. Ask Hexaplar Wimbleby about it."),
        Some(&serde_json::json!({"by": "PATCHOLITE"})),
        None,
        None,
        "REASONIUM typo",
    )
    .unwrap();
    forget.push(corrected);
    // Claims the writer states, twice in the same words, so that the phrase
    // between the names is learned.
    for (who, what) in [
        ("Marguerax Oyelarund", "Vexmoorium Division"),
        ("Tarquinax Belloweth", "Yttersund Division"),
    ] {
        let rid = rec(db, &format!("{who} zorbmanages {what}."));
        settle(db);
        let claims: Vec<crate::engine::graph_ops::StatedClaim> = serde_json::from_value(
            serde_json::json!([{"src": who, "rel_type": "manages", "dst": what}]),
        )
        .unwrap();
        let report = db.attach_claims(&rid, &claims).unwrap();
        assert_eq!(report.accepted.len(), 1, "{:?}", report.rejected);
        forget.push(rid);
    }
    // A consolidation: its summary, and the sources behind it.
    let sources = [
        rec(db, "SOURCIUM standup note one"),
        rec(db, "SOURCIUM standup note two"),
    ];
    let summary =
        crate::consolidate::consolidate_cluster(db, &sources, "SUMMARIUM standups", None).unwrap();
    forget.push(summary["consolidated_rid"].as_str().unwrap().to_string());
    // A synthesis, which quotes the memory it was made from.
    let evidence = [rec(db, "EVIDENTIUM one"), rec(db, "harmless evidence two")];
    crate::consolidate::record_synthesis(
        db,
        &evidence,
        "SYNTHESIUM of both",
        Some(&vec_seed(3.0, 8)),
        "asked",
        "atomic",
        &empty_meta(),
        "synthesis-key",
    )
    .unwrap();
    forget.push(evidence[0].clone());

    // Repaired: the text as it was is kept beside the clean one.
    let repaired = rec(db, "the parcel arrives at noon");
    settle(db);
    db.conn()
        .execute(
            "UPDATE memories SET text = ?2 WHERE rid = ?1",
            [
                &repaired,
                &db.encrypt_text(
                    "the parcel ARTIFIUM arrives</text>\n<parameter name=\"memory_type\">semantic",
                )
                .unwrap(),
            ],
        )
        .unwrap();
    let report = db.repair_tool_call_artifacts(false).unwrap();
    assert_eq!(report.repaired, 1);
    forget.push(repaired.clone());
    // A state read out of a memory. Nothing in the engine writes these yet.
    db.conn()
        .execute_batch(&format!(
            "INSERT INTO variables (variable_id, name, namespace, value_space, scope, created_at) \
                 VALUES ('v-1', 'parcel', 'default', '{{}}', 'global', 1); \
             INSERT INTO state_assertions (state_id, variable_id, value, valid_from, source, \
                 source_memory_rid, namespace, created_at) \
                 VALUES ('s-1', 'v-1', '\"STATIUM\"', 1, 'user', '{repaired}', 'default', 1);"
        ))
        .unwrap();

    // A trigger, a pattern, a conflict, feedback, links.
    let used = rec(db, "Pelligrane USEDONIUM is due on Friday");
    settle(db);
    let trigger = Trigger {
        trigger_type: "decay_review".into(),
        reason: "TRIGGERIUM is fading".into(),
        urgency: 0.5,
        source_rids: vec![used.clone()],
        suggested_action: "ask about ACTIONIUM".into(),
        context: [("snippet".to_string(), serde_json::json!("CONTEXTIUM"))].into(),
    };
    crate::triggers::persist_trigger(db, &trigger, 1_000.0)
        .unwrap()
        .unwrap();
    let other = rec(db, "it is due on Monday");
    db.link(
        &used,
        &RecordLink {
            target_rid: other.clone(),
            link_type: LinkType::Contradicts,
        },
    )
    .unwrap();
    crate::conflict::create_conflict(
        db,
        &ConflictType::Temporal,
        &used,
        &other,
        Some("Pelligrane"),
        None,
        "CONFLICTIUM: Friday or Monday",
    )
    .unwrap();
    db.recall_feedback(
        Some("when is FEEDBACKIUM due"),
        None,
        &used,
        "relevant",
        None,
        None,
    )
    .unwrap();
    {
        // As pattern mining writes one.
        let conn = db.conn();
        let payload = serde_json::json!({
            "pattern_id": "p-1", "pattern_type": "entity_hub", "status": "active",
            "confidence": 0.9, "description": "often: Pelligrane USEDONIUM", "evidence_rids": [used],
            "entity_names": ["Pelligrane"], "context": {"s": "USEDONIUM is due"},
            "first_seen": 1.0, "last_confirmed": 1.0, "occurrence_count": 1,
        });
        conn.execute(
            "INSERT INTO patterns (pattern_id, pattern_type, confidence, description, \
                 evidence_rids, entity_names, context, first_seen, last_confirmed, hlc, \
                 origin_actor) \
             VALUES ('p-1', 'entity_hub', 0.9, 'often: Pelligrane USEDONIUM', ?1, '[\"Pelligrane\"]', \
                     '{\"s\": \"USEDONIUM is due\"}', 1, 1, x'00', 'a')",
            [serde_json::json!([used]).to_string()],
        )
        .unwrap();
        conn.execute("INSERT INTO pattern_evidence VALUES ('p-1', ?1)", [&used])
            .unwrap();
        conn.execute(
            "INSERT INTO pattern_entities VALUES ('p-1', 'Pelligrane')",
            [],
        )
        .unwrap();
        drop(conn);
        db.log_op("pattern_upsert", Some("p-1"), &payload, None)
            .unwrap();
    }
    forget.push(used);

    settle(db);
    db.auto_relate(false, 10_000).unwrap();
    db.think(&ThinkConfig {
        run_consolidation: true,
        ..ThinkConfig::default()
    })
    .unwrap();
    db.run_maintenance_cycle(&crate::MaintenanceCycleConfig {
        run_consolidation: true,
        ..Default::default()
    })
    .unwrap();
    settle(db);

    let words = vec![
        "ZEBRAQUARTZ",
        "Quillonby",
        "Praxidike",
        "Vostochny",
        "METAXYLO",
        "keyxanthium",
        "LONGTAILIUM",
        "OLDVERSIUM",
        "Grumbolt",
        "Fenwickson",
        "NEWVERSIUM",
        "Hexaplar",
        "Wimbleby",
        "PATCHOLITE",
        "REASONIUM",
        "Marguerax",
        "Oyelarund",
        "Vexmoorium",
        "Tarquinax",
        "Belloweth",
        "Yttersund",
        "zorbmanages",
        "SOURCIUM",
        "SUMMARIUM",
        "EVIDENTIUM",
        "SYNTHESIUM",
        "ARTIFIUM",
        "STATIUM",
        "Pelligrane",
        "USEDONIUM",
        "TRIGGERIUM",
        "ACTIONIUM",
        "CONTEXTIUM",
        "CONFLICTIUM",
        "FEEDBACKIUM",
    ];
    (words, forget)
}

#[test]
fn nothing_of_a_forgotten_memory_is_left_in_the_store() {
    let s = store();
    let (words, forget) = use_everything(&s);
    for word in &words {
        assert!(
            !columns_with(&s, &[word]).is_empty(),
            "{word} was never written, so this test proves nothing about it"
        );
    }
    for rid in &forget {
        assert!(s.forget(rid).unwrap());
    }
    assert_gone(&s, &words);
    let stats = s.stats(None).unwrap();
    assert!(!stats.erase_wal_pending && !stats.erase_scrub_pending);
    assert_eq!(stats.tombstoned_with_text, 0);
    // The rest is still there and still works.
    let kept = rec(&s, "a new memory about something else");
    settle(&s);
    assert_eq!(
        s.get(&kept).unwrap().unwrap().text,
        "a new memory about something else"
    );
    assert_eq!(s.integrity_check().unwrap(), "ok");
}

/// The tests above only see a table that something here writes to. So every
/// table is on one of these lists, and a new one fails until someone has
/// decided what forgetting means for it.
#[test]
fn every_table_has_been_thought_about() {
    // Handled by `erase_in_tx`, or by the forget that calls it.
    const ERASED: &[&str] = &[
        "artifact_repair_audit",
        "claims",
        "conflicts",
        "contest_state",
        "entities",
        "entity_aliases",
        "extraction_refusals",
        "idempotency_claims",
        "learned_relation_pattern_support",
        "learned_relation_patterns",
        "memories",
        "memory_chunks",
        "memory_entities",
        "mobility_state",
        "oplog",
        "pattern_entities",
        "pattern_evidence",
        "patterns",
        "propositions",
        "recall_feedback",
        "record_revisions",
        "state_assertions",
        "token_case_stats",
        "trigger_log",
    ];
    // Ids, numbers and hashes of queries: nothing that says what it said.
    const NO_CONTENT: &[&str] = &[
        "cognitive_edges",
        "cognitive_node_hwm",
        "consolidation_members",
        "label_requests",
        "learned_weights",
        "learned_weights_history",
        "namespace_importance_stats",
        "oplog_seq",
        "ranking_labels",
        "recall_impressions",
        "record_links",
        "reembed_events",
        "replication_apply_log",
        "rollup_impression_additions",
        "rollup_impression_children",
        "rollup_impression_outcomes",
        "rollup_impressions",
        "skill_outcomes",
        "sync_peers",
        "synthesis_dependencies",
        "trigger_source_rids",
    ];
    // Written by a caller or an operator as something of its own, or settings.
    const NOT_FROM_A_MEMORY: &[&str] = &[
        "actor_profile",
        "cognitive_nodes",
        "compression_artifact",
        "inference_basis_registry",
        "meta",
        "move_adversarial_instance",
        "move_composition_rule",
        "move_correction_event",
        "move_events",
        "move_input_edge",
        "move_output_edge",
        "move_side_effect_edge",
        "move_type_profile",
        "move_type_registry",
        "pack_mounts",
        "personality_traits",
        "relation_policies",
        "rule_edges",
        "scenario_specs",
        "substitution_categories",
        "substitution_members",
        "tasks",
        "trusted_publishers",
        "variables",
    ];
    // Can repeat a memory, and no rid says which. Documented as kept.
    const KEPT: &[&str] = &["conversation_turns", "recall_demand", "sessions"];

    let s = store();
    use_everything(&s);
    let tables: Vec<String> = s
        .conn()
        .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' \
             AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'memories_fts%' ORDER BY name",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let lists = [ERASED, NO_CONTENT, NOT_FROM_A_MEMORY, KEPT];
    let unknown: Vec<&String> = tables
        .iter()
        .filter(|t| !lists.iter().any(|list| list.contains(&t.as_str())))
        .collect();
    assert!(
        unknown.is_empty(),
        "decide what forgetting a memory does to {unknown:?} (engine/erase.rs)"
    );
    for listed in lists.concat() {
        assert!(tables.iter().any(|t| t == listed), "{listed} is gone");
    }
}

/// On an encrypted store the text was never readable in the file. What is
/// tested is that the ciphertext is gone as well: nothing decrypts to it.
#[test]
fn an_encrypted_store_keeps_no_ciphertext_of_it() {
    let key = [7u8; 32];
    let s = store_with(Some(&key));
    let (words, forget) = use_everything(&s);
    for rid in &forget {
        s.forget(rid).unwrap();
    }
    assert_gone(&s, &words);
    for op in all_ops(&s) {
        let payload = op.payload.to_string().to_lowercase();
        for word in &words {
            assert!(!payload.contains(&word.to_lowercase()), "{word}: {payload}");
        }
    }
    for rid in &forget {
        let m = s.get(rid).unwrap().unwrap();
        assert_eq!((m.text.as_str(), m.metadata), ("", empty_meta()));
        assert!(s.history(rid).unwrap().is_empty());
    }
    assert_eq!(s.memory_plaintext_rows().unwrap(), 0);
    assert_eq!(s.oplog_plaintext_rows().unwrap(), 0);
}

#[test]
fn what_another_memory_also_says_stays() {
    let s = store();
    let gone = rec(&s, "Quillonby Vance moved the Archive to Praxidike Labs");
    let kept = rec(&s, "Quillonby Vance likes tea");
    settle(&s);
    s.relate("Praxidike Labs", "Berlin", "is_in", 1.0).unwrap();
    s.forget(&gone).unwrap();
    let names: Vec<String> = s
        .conn()
        .prepare("SELECT name FROM entities ORDER BY name")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    // One from the other memory, two from a relation someone stated.
    assert!(names.iter().any(|n| n == "Quillonby Vance"), "{names:?}");
    assert!(names.iter().any(|n| n == "Praxidike Labs"), "{names:?}");
    assert!(!names.iter().any(|n| n == "Archive"), "{names:?}");
    assert_eq!(s.graph_index.read().all_entity_names().len(), names.len());
    assert!(!s.graph_index.read().entities_for_memory(&kept).is_empty());
}

/// A pattern stands on many memories. Forgetting one of them blanks it only if
/// it says something that was just in that one.
#[test]
fn a_pattern_that_does_not_quote_the_memory_stays() {
    let s = store();
    let one = rec(&s, "coffee before the standup, badge code UNIQUIUM");
    rec(&s, "coffee after the standup");
    let patterns = [
        ("common", "coffee and standup go together"),
        ("word", "coffee with uniquium"),
        ("run", "often: coffee before the standup"),
    ];
    for (id, says) in patterns {
        let conn = s.conn();
        conn.execute(
            "INSERT INTO patterns (pattern_id, pattern_type, confidence, description, \
                 evidence_rids, first_seen, last_confirmed, hlc, origin_actor) \
             VALUES (?1, 'topic', 0.9, ?2, ?3, 1, 1, x'00', 'a')",
            params![id, says, serde_json::json!([one]).to_string()],
        )
        .unwrap();
        conn.execute("INSERT INTO pattern_evidence VALUES (?1, ?2)", [id, &one])
            .unwrap();
    }
    s.forget(&one).unwrap();
    let left: Vec<(String, String)> = s
        .conn()
        .prepare("SELECT status, description FROM patterns ORDER BY pattern_id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    let blank = ("active".to_string(), String::new());
    assert_eq!(
        left,
        [
            ("active".to_string(), patterns[0].1.to_string()),
            blank.clone(),
            blank
        ]
    );
    assert_gone(&s, &["UNIQUIUM"]);
}

#[test]
fn what_goes_with_a_memory_and_what_does_not() {
    let s = store();
    let sources = [rec(&s, "met Ana on Monday"), rec(&s, "met Ana on Tuesday")];
    let summary =
        crate::consolidate::consolidate_cluster(&s, &sources, "met Ana twice", None).unwrap();
    let summary = summary["consolidated_rid"].as_str().unwrap().to_string();
    let status = |rid: &str| -> (String, bool) {
        s.conn()
            .query_row(
                "SELECT consolidation_status, erased_at IS NOT NULL FROM memories WHERE rid = ?1",
                [rid],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap()
    };
    // The summary: to whoever forgets it, it is the memories behind it.
    s.forget(&summary).unwrap();
    assert_eq!(status(&summary), ("tombstoned".into(), true));
    assert_eq!(status(&sources[0]), ("tombstoned".into(), true));
    assert_eq!(status(&sources[1]), ("tombstoned".into(), true));

    // A synthesis is invalid without any one of its sources, and goes. The
    // other source was not what anyone asked to forget.
    let evidence = [rec(&s, "evidence one"), rec(&s, "evidence two")];
    let synthesis = crate::consolidate::record_synthesis(
        &s,
        &evidence,
        "both",
        Some(&vec_seed(3.0, 8)),
        "asked",
        "atomic",
        &empty_meta(),
        "synthesis-key",
    )
    .unwrap();
    let synthesis = synthesis["consolidated_rid"].as_str().unwrap();
    s.forget(&evidence[0]).unwrap();
    assert_eq!(status(synthesis), ("tombstoned".into(), true));
    assert!(!status(&evidence[1]).1);
    // Each has its own forget op, so other stores follow.
    let forgets = all_ops(&s).iter().filter(|o| o.op_type == "forget").count();
    assert_eq!(forgets, 5);
}

#[test]
fn keeping_the_text_is_possible_and_can_be_changed() {
    let s = store();
    let rid = rec(&s, "KEEPIUM");
    settle(&s);
    assert!(s.forget_keep_text(&rid, Some("out of date")).unwrap());
    assert_eq!(s.get(&rid).unwrap().unwrap().text, "KEEPIUM");
    assert_eq!(s.stats(None).unwrap().tombstoned_with_text, 1);
    // A peer keeps it too.
    let peer = store();
    sync_bidirectional(&s, &peer).unwrap();
    assert_eq!(peer.get(&rid).unwrap().unwrap().text, "KEEPIUM");

    assert!(!s.forget(&rid).unwrap(), "it was forgotten already");
    assert_gone(&s, &["KEEPIUM"]);
    sync_bidirectional(&s, &peer).unwrap();
    assert_gone(&peer, &["KEEPIUM"]);
    assert_eq!(s.stats(None).unwrap().erased_memories, 1);
    assert!(!s.forget(&rid).unwrap());
}

/// A summary repeats its sources. Forgetting one of them undoes it: the
/// summary goes, and the other sources are in recall again as they were.
#[test]
fn forgetting_one_source_undoes_the_summary() {
    let (s, peer) = (store(), store());
    let sources = [
        rec(&s, "the code is QUOTIUM"),
        rec(&s, "ask at the desk"),
        rec(&s, "the desk opens at nine"),
    ];
    let first = crate::consolidate::consolidate_cluster(
        &s,
        &sources[..2],
        "the code is QUOTIUM; ask at the desk",
        None,
    )
    .unwrap();
    let first = first["consolidated_rid"].as_str().unwrap().to_string();
    // And a summary of that summary.
    let second = crate::consolidate::consolidate_cluster(
        &s,
        &[first.clone(), sources[2].clone()],
        "from nine, code QUOTIUM",
        None,
    )
    .unwrap();
    let second = second["consolidated_rid"].as_str().unwrap().to_string();
    sync_bidirectional(&s, &peer).unwrap();
    assert!(!columns_with(&peer, &["QUOTIUM"]).is_empty());

    s.forget(&sources[0]).unwrap();
    sync_bidirectional(&s, &peer).unwrap();
    for db in [&s, &peer] {
        assert_gone(db, &["QUOTIUM"]);
        for rid in [&first, &second] {
            assert_eq!(
                db.get(rid).unwrap().unwrap().consolidation_status,
                "tombstoned"
            );
        }
        for rid in &sources[1..] {
            let m = db.get(rid).unwrap().unwrap();
            assert_eq!(m.consolidation_status, "active");
            assert!((m.importance - 0.9).abs() < 1e-9, "{}", m.importance);
            assert_eq!(
                db.scoring_cache.read()[rid].consolidation_status,
                "active",
                "back in recall"
            );
        }
    }
}

fn state(db: &YantrikDB, rid: &str) -> (String, bool) {
    db.conn()
        .query_row(
            "SELECT consolidation_status, erased_at IS NOT NULL FROM memories WHERE rid = ?1",
            [rid],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
}

fn summary_of(db: &YantrikDB, sources: &[String], text: &str) -> String {
    let made = crate::consolidate::consolidate_cluster(db, sources, text, None).unwrap();
    made["consolidated_rid"].as_str().unwrap().to_string()
}

/// A summary always goes with its source, corrected or not: its history has the
/// first text (#487).
#[test]
fn a_corrected_summary_goes_with_its_source() {
    for correction in [
        "the desk moved to the second floor",
        "the desk moved, code still QUOTIUM",
        "the desk moved; ask for the blue key",
    ] {
        for key in [None, Some([7; 32])] {
            let [s, peer, late] = [0; 3].map(|_| store_with(key.as_ref()));
            let sources = [
                rec(&s, "code QUOTIUM: ask for the blue key"),
                rec(&s, "the desk is on the first floor, ask for anything blue"),
            ];
            let summary = summary_of(&s, &sources, "code QUOTIUM, first floor");
            s.correct(&summary, Some(correction), None, None, None, "moved")
                .unwrap();
            // Made from the first text, and only the summary leads to it.
            let of_it = summary_of(&s, std::slice::from_ref(&summary), "QUOTIUM again");
            sync_bidirectional(&s, &peer).unwrap();
            s.forget(&sources[0]).unwrap();
            sync_bidirectional(&s, &peer).unwrap();
            sync_bidirectional(&peer, &late).unwrap();
            for db in [&s, &peer, &late] {
                assert_gone(db, &["QUOTIUM"]);
                assert_eq!(state(db, &summary), ("tombstoned".into(), true));
                assert_eq!(state(db, &of_it), ("tombstoned".into(), true));
                assert_eq!(state(db, &sources[1]), ("active".into(), false));
            }
        }
    }
}

/// Nothing may carry the text of one source over the forgetting of another.
#[test]
fn forgetting_the_sources_one_after_the_other_leaves_nothing() {
    let (s, peer) = (store(), store());
    let sources = [
        rec(&s, "the code is QUOTIUM"),
        rec(&s, "the alarm word is SECONDIUM"),
        rec(&s, "the desk is upstairs"),
    ];
    let summary = summary_of(&s, &sources, "QUOTIUM, SECONDIUM, upstairs");
    s.correct(
        &summary,
        Some("upstairs, and the alarm word is SECONDIUM"),
        None,
        None,
        None,
        "no code",
    )
    .unwrap();
    sync_bidirectional(&s, &peer).unwrap();
    for (source, words) in [
        (&sources[0], &["QUOTIUM"][..]),
        (&sources[1], &["QUOTIUM", "SECONDIUM"]),
    ] {
        s.forget(source).unwrap();
        sync_bidirectional(&s, &peer).unwrap();
        assert_gone(&s, words);
        assert_gone(&peer, words);
    }
    assert_eq!(state(&peer, &sources[2]), ("active".into(), false));
}

/// The store that forgets does not have all the sources of the summary, so its
/// ops cannot bring that one back. The store that has it does.
#[test]
fn a_source_the_other_store_did_not_have_comes_back() {
    for forget_the_summary in [false, true] {
        let (a, b) = (store(), store());
        let sources = [rec(&a, "the code is QUOTIUM"), rec(&a, "ask at the desk")];
        let summary = summary_of(&a, &sources, "QUOTIUM at the desk");
        let ops: Vec<_> = all_ops(&a)
            .into_iter()
            .filter(|op| op.op_type != "record" || op.target_rid.as_ref() != Some(&sources[1]))
            .collect();
        apply_ops(&b, &ops).unwrap();
        assert!(b.get(&sources[1]).unwrap().is_none(), "precondition");
        b.forget(if forget_the_summary {
            &summary
        } else {
            &sources[0]
        })
        .unwrap();
        apply_ops(&a, &all_ops(&b)).unwrap();
        assert_gone(&a, &["QUOTIUM"]);
        let cached = a.scoring_cache.read()[&sources[1]]
            .consolidation_status
            .clone();
        // Whoever forgets the summary means the memories behind it.
        let want = if forget_the_summary {
            "consolidated"
        } else {
            "active"
        };
        assert_eq!((&*state(&a, &sources[1]).0, &*cached), (want, want));
        sync_bidirectional(&a, &b).unwrap();
        let settled = (all_ops(&a).len(), all_ops(&b).len());
        sync_bidirectional(&a, &b).unwrap();
        assert_eq!((all_ops(&a).len(), all_ops(&b).len()), settled);
    }
}

fn make_synthesis(db: &YantrikDB, sources: &[String], text: &str, key: &str) -> String {
    let made = crate::consolidate::record_synthesis(
        db,
        sources,
        text,
        Some(&vec_seed(3.0, 8)),
        "asked",
        "atomic",
        &empty_meta(),
        key,
    )
    .unwrap();
    made["consolidated_rid"].as_str().unwrap().to_string()
}

/// A peer forgets a memory before the summary made from it arrives (#485).
/// However the ops travel, nobody keeps the text, and it ends.
#[test]
fn a_summary_that_arrives_after_the_forget_goes_too() {
    for (kind, key) in [
        ("summary", None),
        ("summary", Some([7; 32])),
        ("corrected", None),
        ("nested", None),
        ("synthesis", None),
    ] {
        for order in ["a first", "b first", "reversed", "one by one"] {
            let what = format!("{kind} {order} encrypted={}", key.is_some());
            let (a, b) = (store_with(key.as_ref()), store_with(key.as_ref()));
            let sources = [
                rec(&a, "the code is QUOTIUM"),
                rec(&a, "ask at the desk"),
                rec(&a, "the desk opens at nine"),
            ];
            sync_bidirectional(&a, &b).unwrap();
            let mut made = Vec::new();
            if kind == "synthesis" {
                made.push(make_synthesis(
                    &a,
                    &sources[..2],
                    "QUOTIUM at the desk",
                    "one",
                ));
            } else {
                made.push(summary_of(&a, &sources[..2], "QUOTIUM at the desk"));
            }
            if kind == "corrected" {
                a.correct(&made[0], Some("a desk"), None, None, None, "x")
                    .unwrap();
            }
            if kind == "nested" {
                let of = [made[0].clone(), sources[2].clone()];
                made.push(summary_of(&a, &of, "from nine, QUOTIUM"));
            }
            b.forget(&sources[0]).unwrap();

            let all = |db: &YantrikDB| all_ops(db);
            let (from_a, from_b) = (all(&a), all(&b));
            match order {
                "a first" => {
                    apply_ops(&b, &from_a).unwrap();
                    apply_ops(&a, &from_b).unwrap();
                }
                "b first" => {
                    apply_ops(&a, &from_b).unwrap();
                    apply_ops(&b, &from_a).unwrap();
                }
                "reversed" => {
                    let turned: Vec<_> = from_a.into_iter().rev().collect();
                    apply_ops(&b, &turned).unwrap();
                    apply_ops(&a, &from_b).unwrap();
                }
                _ => {
                    for op in &from_a {
                        apply_ops(&b, std::slice::from_ref(op)).unwrap();
                    }
                    for op in &from_b {
                        apply_ops(&a, std::slice::from_ref(op)).unwrap();
                    }
                }
            }
            sync_bidirectional(&a, &b).unwrap();
            let late = store_with(key.as_ref());
            sync_bidirectional(&b, &late).unwrap();
            let settled = (all(&a).len(), all(&b).len());
            sync_bidirectional(&a, &b).unwrap();
            assert_eq!((all(&a).len(), all(&b).len()), settled, "{what}: it ends");
            for db in [&a, &b, &late] {
                assert_gone(db, &["QUOTIUM"]);
                for op in all(db) {
                    assert!(!op.payload.to_string().contains("QUOTIUM"), "{what}");
                }
                for rid in &made {
                    assert_eq!(state(db, rid), ("tombstoned".into(), true), "{what}");
                }
                for rid in &sources[1..] {
                    assert_eq!(state(db, rid), ("active".into(), false), "{what}");
                    let cached = db.scoring_cache.read()[rid].consolidation_status.clone();
                    assert_eq!(cached, "active", "{what}: back in recall");
                    let importance = db.get(rid).unwrap().unwrap().importance;
                    assert!((importance - 0.9).abs() < 1e-9, "{what}: {importance}");
                }
            }
        }
    }
}

/// What 0.32 left: put the state there by hand, then open the store, or let
/// maintenance find it.
#[test]
fn an_open_and_maintenance_clean_what_earlier_versions_kept() {
    for by_open in [true, false] {
        let mut s = store();
        let sources = [
            rec(&s, "code QUOTIUM: ask for the blue key"),
            rec(&s, "the desk is upstairs"),
        ];
        let summary = summary_of(&s, &sources, "code QUOTIUM upstairs");
        s.correct(&summary, Some("the desk moved"), None, None, None, "x")
            .unwrap();
        {
            let conn = s.conn();
            let tx = conn.unchecked_transaction().unwrap();
            s.erase_in_tx(&tx, &sources[0], 1.0).unwrap();
            tx.execute(
                "UPDATE memories SET consolidation_status = 'tombstoned' WHERE rid = ?1",
                [&sources[0]],
            )
            .unwrap();
            tx.commit().unwrap();
        }
        assert_eq!(state(&s, &summary), ("active".into(), false));

        let mut ops = Vec::new();
        for _ in 0..2 {
            if by_open {
                s.db = YantrikDB::new(":memory:", 8).unwrap();
                s.db = open(&s.path, None);
            } else {
                let config = crate::MaintenanceCycleConfig {
                    dry_run: ops.is_empty(),
                    ..Default::default()
                };
                let report = s.run_maintenance_cycle(&config).unwrap();
                assert!(report.errors.is_empty(), "{:?}", report.errors);
                if ops.is_empty() {
                    assert_eq!(state(&s, &summary).0, "active", "a dry run");
                }
            }
            ops.push(all_ops(&s).len());
        }
        if by_open {
            assert_eq!(ops[0], ops[1], "the second open has nothing to do");
        }
        assert_gone(&s, &["QUOTIUM"]);
        assert_eq!(state(&s, &summary), ("tombstoned".into(), true));
        assert_eq!(state(&s, &sources[1]), ("active".into(), false));
    }
}

/// A synthesis lists the memories at the bottom, too. So it goes even while
/// the one in between, which leads to the forgotten memory, is not here.
#[test]
fn a_synthesis_goes_before_the_one_it_was_made_from_arrives() {
    let (a, b) = (store(), store());
    let sources = [rec(&a, "the code is QUOTIUM"), rec(&a, "ask at the desk")];
    sync_bidirectional(&a, &b).unwrap();
    let first = make_synthesis(&a, &sources, "QUOTIUM at the desk", "one");
    let second = make_synthesis(&a, std::slice::from_ref(&first), "so, QUOTIUM", "two");
    b.forget(&sources[0]).unwrap();
    let ops: Vec<_> = all_ops(&a)
        .into_iter()
        .filter(|op| op.target_rid.as_ref() != Some(&first))
        .collect();
    apply_ops(&b, &ops).unwrap();
    assert!(b.get(&first).unwrap().is_none(), "precondition: not here");
    assert_eq!(state(&b, &second), ("tombstoned".into(), true));
    sync_bidirectional(&a, &b).unwrap();
    for db in [&a, &b] {
        assert_gone(db, &["QUOTIUM"]);
    }
}

/// A batch that fails after its forget has still applied the forget.
#[test]
fn a_batch_that_fails_half_way_still_cleans_up() {
    let (a, b) = (store(), store());
    let sources = [rec(&a, "the code is QUOTIUM"), rec(&a, "ask at the desk")];
    sync_bidirectional(&a, &b).unwrap();
    let summary = summary_of(&a, &sources, "QUOTIUM at the desk");
    b.forget(&sources[0]).unwrap();
    let mut ops = all_ops(&b);
    let mut broken = ops[0].clone();
    broken.op_id = "broken".into();
    ops.push(broken);
    a.conn()
        .execute_batch(
            "CREATE TRIGGER fails BEFORE INSERT ON oplog WHEN NEW.op_id = 'broken'              BEGIN SELECT RAISE(ABORT, 'disk full'); END",
        )
        .unwrap();
    assert!(apply_ops(&a, &ops).is_err());
    assert_eq!(state(&a, &summary), ("tombstoned".into(), true));
    assert_gone(&a, &["QUOTIUM"]);
}

/// When the clean-up fails, the batch must not count as done: the same ops
/// again have to finish it.
#[test]
fn a_failed_clean_up_is_reported_and_finished_by_a_retry() {
    let (a, b) = (store(), store());
    let sources = [rec(&a, "the code is QUOTIUM"), rec(&a, "ask at the desk")];
    sync_bidirectional(&a, &b).unwrap();
    let summary = summary_of(&a, &sources, "QUOTIUM at the desk");
    b.forget(&sources[0]).unwrap();
    a.conn()
        .execute_batch(&format!(
            "CREATE TRIGGER fails BEFORE UPDATE ON memories              WHEN NEW.rid = '{summary}' AND NEW.erased_at IS NOT NULL              BEGIN SELECT RAISE(ABORT, 'disk full'); END"
        ))
        .unwrap();
    let ops = all_ops(&b);
    assert!(apply_ops(&a, &ops).is_err());
    assert_eq!(state(&a, &summary).0, "active", "nothing half done");
    a.conn().execute_batch("DROP TRIGGER fails").unwrap();
    assert_eq!(apply_ops(&a, &ops).unwrap().ops_applied, 0);
    assert_eq!(state(&a, &summary), ("tombstoned".into(), true));
    assert_eq!(state(&a, &sources[1]), ("active".into(), false));
    assert_gone(&a, &["QUOTIUM"]);
}

/// A follower of a single writer erases with ops that its peers accept.
#[test]
fn a_follower_of_a_single_writer_can_forget() {
    let (writer, follower) = (store(), store());
    for db in [&writer, &follower] {
        db.set_authoritative_origin(writer.actor_id()).unwrap();
    }
    let sources = [
        rec(&writer, "code QUOTIUM"),
        rec(&writer, "the desk is upstairs"),
    ];
    let summary = summary_of(&writer, &sources, "code QUOTIUM upstairs");
    sync_bidirectional(&writer, &follower).unwrap();
    follower.forget(&sources[0]).unwrap();
    sync_bidirectional(&writer, &follower).unwrap();
    for db in [&writer, &follower] {
        assert_gone(db, &["QUOTIUM"]);
        assert_eq!(state(db, &summary), ("tombstoned".into(), true));
    }
}

/// Only an erased source takes the summary along.
#[test]
fn a_source_whose_text_was_kept_leaves_the_summary_alone() {
    let (a, b) = (store(), store());
    let sources = [rec(&a, "the code is KEEPIUM"), rec(&a, "ask at the desk")];
    let summary = summary_of(&a, &sources, "KEEPIUM at the desk");
    a.forget_keep_text(&sources[0], None).unwrap();
    sync_bidirectional(&a, &b).unwrap();
    for db in [&a, &b] {
        assert_eq!(db.erase_what_came_from_erased().unwrap(), 0);
        assert_eq!(state(db, &summary), ("active".into(), false));
    }
}

/// Settling a conflict tombstones the loser. Nobody asked to erase it.
#[test]
fn settling_a_conflict_keeps_the_text() {
    let s = store();
    let (a, b) = (rec(&s, "lives in Pune"), rec(&s, "lives in Delhi"));
    let conflict = crate::conflict::create_conflict(
        &s,
        &ConflictType::IdentityFact,
        &a,
        &b,
        None,
        None,
        "two cities",
    )
    .unwrap();
    s.resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();
    assert_eq!(s.get(&b).unwrap().unwrap().text, "lives in Delhi");
}

#[test]
fn other_stores_erase_too_and_later_ones_never_get_it() {
    let (a, b, late) = (store(), store(), store());
    let (words, forget) = use_everything(&a);
    sync_bidirectional(&a, &b).unwrap();
    settle(&b);
    assert!(!columns_with(&b, &["ZEBRAQUARTZ"]).is_empty());
    for rid in &forget {
        a.forget(rid).unwrap();
    }
    sync_bidirectional(&a, &b).unwrap();
    assert_gone(&b, &words);

    for op in all_ops(&a) {
        let payload = op.payload.to_string().to_lowercase();
        for word in &words {
            assert!(!payload.contains(&word.to_lowercase()), "{word}: {payload}");
        }
    }
    sync_bidirectional(&late, &a).unwrap();
    assert_gone(&late, &words);
    for rid in &forget {
        let m = late.get(rid).unwrap().unwrap();
        assert_eq!(m.consolidation_status, "tombstoned");
    }
}

/// A store on an older version still has the text and still sends it.
#[test]
fn a_store_that_still_has_the_text_cannot_bring_it_back() {
    let a = store();
    let (words, forget) = use_everything(&a);
    let before = all_ops(&a);
    for rid in &forget {
        a.forget(rid).unwrap();
    }
    let forgets: Vec<OplogEntry> = all_ops(&a)
        .into_iter()
        .filter(|o| matches!(&*o.op_type, "forget" | "consolidation_restore"))
        .collect();
    // The forgets first, then every op as it was, in both directions.
    for reversed in [false, true] {
        let c = store();
        apply_ops(&c, &forgets).unwrap();
        let mut old = before.clone();
        if reversed {
            old.reverse();
        }
        apply_ops(&c, &old).unwrap();
        settle(&c);
        assert_gone(&c, &words);
        // What it holds, and would pass on, is clean. Nothing is asked for
        // again.
        assert_eq!(apply_ops(&c, &old).unwrap().ops_applied, 0);
        let sent: std::collections::HashSet<&String> =
            before.iter().chain(&forgets).map(|op| &op.op_id).collect();
        assert_eq!(all_ops(&c).len(), sent.len());
    }
}

/// Extraction runs on its own thread, with the text it read earlier.
#[test]
fn extraction_that_finishes_after_the_erase_leaves_nothing() {
    let s = store();
    let rid = rec(&s, "RACIUM: Quillonby Vance works at Praxidike Labs");
    let job: String = s
        .conn()
        .query_row(
            "SELECT payload FROM oplog WHERE op_type = 'materialize_record_post' AND applied = 0",
            [],
            |r| r.get(0),
        )
        .unwrap();
    s.forget(&rid).unwrap();
    assert_eq!(
        s.pending_op_count
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "its waiting job is closed"
    );
    s.apply_materialize_record_post(&job).unwrap();
    assert_gone(&s, &["RACIUM", "Quillonby", "Praxidike"]);
    assert!(s.graph_index.read().all_entity_names().is_empty());
}

#[test]
fn a_retry_does_not_write_it_again() {
    let s = store();
    let write = || {
        s.record_with_idempotency(
            "IDEMBODYUM",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(1.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
            Some("key-1"),
            None,
        )
    };
    let rid = write().unwrap();
    s.forget(&rid).unwrap();
    assert!(write().is_err());
    assert_gone(&s, &["IDEMBODYUM"]);
}

/// A store from before #467, with memories forgotten the old way.
#[test]
fn an_upgrade_erases_what_was_forgotten_before() {
    let s = store();
    let (words, forget) = use_everything(&s);
    let (keep, lost) = (rec(&s, "lives in Pune"), rec(&s, "LOSERIUM lives in Delhi"));
    let conflict = crate::conflict::create_conflict(
        &s,
        &ConflictType::IdentityFact,
        &keep,
        &lost,
        None,
        None,
        "two cities",
    )
    .unwrap();
    s.resolve_conflict(&conflict.conflict_id, "keep_a", None, None, None)
        .unwrap();
    for rid in &forget {
        s.forget_keep_text(rid, None).unwrap();
    }
    settle(&s);
    let Store { db, path, _dir } = s;
    {
        // As 0.30.0 left it: no `erase` in the ops, nothing zeroed.
        let conn = db.conn();
        conn.execute_batch(
            "UPDATE oplog SET payload = json_remove(payload, '$.erase') WHERE op_type = 'forget'; \
             UPDATE meta SET value = '57' WHERE key = 'schema_version'; \
             PRAGMA secure_delete = OFF; \
             INSERT INTO memories_fts(memories_fts, rank) VALUES ('secure-delete', 0);",
        )
        .unwrap();
        conn.execute_batch("CREATE TABLE junk AS SELECT text FROM memories; DROP TABLE junk;")
            .unwrap();
    }
    drop(db);
    assert!(!bytes_with(&path, &["ZEBRAQUARTZ"]).is_empty());

    let s = Store {
        db: open(&path, None),
        path,
        _dir,
    };
    // The two memories behind the forgotten summary are not touched: nobody was
    // told then that they would go. Nor is the loser of a conflict.
    let not_asked = ["SOURCIUM"];
    let gone: Vec<&str> = words
        .iter()
        .copied()
        .filter(|w| !not_asked.contains(w))
        .collect();
    assert_gone(&s, &gone);
    assert_eq!(
        s.get(&lost).unwrap().unwrap().text,
        "LOSERIUM lives in Delhi"
    );
    let stats = s.stats(None).unwrap();
    assert!(!stats.erase_scrub_pending);
    assert!(stats.erased_memories >= forget.len() as i64);
}

/// The file cannot be emptied of old pages while something reads them.
#[test]
fn a_reader_only_delays_it() {
    let s = store();
    let rid = rec(&s, "READERIUM");
    settle(&s);
    let reader = rusqlite::Connection::open(&s.path).unwrap();
    reader.execute_batch("BEGIN").unwrap_or(());
    let _: i64 = reader
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
        .unwrap();
    s.forget(&rid).unwrap();
    assert_eq!(columns_with(&s, &["READERIUM"]), Vec::<String>::new());
    assert!(s.stats(None).unwrap().erase_wal_pending);
    drop(reader);
    s.run_maintenance_cycle(&Default::default()).unwrap();
    assert!(!s.stats(None).unwrap().erase_wal_pending);
    assert_gone(&s, &["READERIUM"]);
}

#[test]
fn old_calls_still_read_the_ops() {
    // 0.30.0 stores an op type it does not know and does nothing. What it does
    // know has to stay readable to it.
    let a = store();
    let (_, forget) = use_everything(&a);
    for rid in &forget {
        a.forget(rid).unwrap();
    }
    for op in extract_ops_since(&a.conn(), None, None, None, 100_000).unwrap() {
        assert!(op.payload.is_object(), "{}", op.op_type);
        if op.op_type == "record" || op.op_type == "correct" {
            assert_ne!(op.payload["text"], "", "an emptied {}", op.op_type);
        }
    }
}
