//! `think()` and the trigger calls limited to one namespace (#483).
use super::*;
use crate::error::YantrikDbError;
use crate::types::ThinkConfig;

const OLD: f64 = 86_400.0 * 200.0;

fn rec(db: &YantrikDB, namespace: &str, text: &str, seed: f32) -> String {
    db.record(
        text,
        "semantic",
        0.9,
        0.0,
        604800.0,
        &empty_meta(),
        &vec_seed(seed, 8),
        namespace,
        0.8,
        "general",
        "user",
        None,
    )
    .unwrap()
}

/// In every namespace: a near-duplicate pair, and both old and fading.
fn store(namespaces: &[&str]) -> YantrikDB {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for (i, ns) in namespaces.iter().enumerate() {
        for text in ["the plan is fixed", "the plan is fixed, step one"] {
            rec(&db, ns, &format!("{ns}: {text}"), i as f32 + 1.0);
        }
    }
    db.conn()
        .execute(
            "UPDATE memories SET created_at = created_at - ?1, last_access = last_access - ?1",
            [OLD],
        )
        .unwrap();
    db
}

fn scoped(namespace: Option<&str>) -> ThinkConfig {
    ThinkConfig {
        scan_namespace: namespace.map(str::to_string),
        run_consolidation: false,
        ..Default::default()
    }
}

/// (type, namespaces of its memories) of every stored trigger.
fn triggers(db: &YantrikDB) -> Vec<(String, Vec<String>)> {
    db.get_trigger_history(None, 500)
        .unwrap()
        .into_iter()
        .map(|t| {
            let of = |rid: &String| {
                db.conn()
                    .query_row(
                        "SELECT namespace FROM memories WHERE rid = ?1",
                        [rid],
                        |r| r.get(0),
                    )
                    .unwrap()
            };
            (t.trigger_type, t.source_rids.iter().map(of).collect())
        })
        .collect()
}

fn types(found: &[(String, Vec<String>)], namespace: &str) -> Vec<String> {
    let mut types: Vec<String> = found
        .iter()
        .filter(|(_, of)| of.iter().any(|n| n == namespace))
        .map(|(t, _)| t.clone())
        .collect();
    types.sort();
    types.dedup();
    types
}

#[test]
fn a_scoped_think_makes_triggers_of_that_namespace_only() {
    let all = ["decay_review", "redundancy", "temporal_drift"];
    let db = store(&["ns-a", "ns-b"]);
    let result = db.think(&scoped(Some("ns-a"))).unwrap();
    let found = triggers(&db);
    assert_eq!(types(&found, "ns-a"), all);
    assert!(types(&found, "ns-b").is_empty());
    assert!(found.iter().all(|(_, of)| !of.is_empty()));
    assert!(!result.triggers.is_empty());
    let (a, every) = (
        db.get_pending_triggers_in(Some("ns-a"), 100).unwrap(),
        db.get_pending_triggers(100).unwrap(),
    );
    assert_eq!(a.len(), every.len());

    let control = store(&["ns-a", "ns-b"]);
    control.think(&scoped(None)).unwrap();
    let found = triggers(&control);
    assert_eq!(types(&found, "ns-a"), all);
    assert_eq!(types(&found, "ns-b"), all);
}

/// Checks that stop after a number of rows must count the rows of the
/// namespace, not fill up with those of its neighbours.
#[test]
fn neighbours_do_not_use_up_the_limit() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for i in 0..12 {
        rec(&db, "ns-a", &format!("note number {i}"), i as f32);
    }
    rec(&db, "ns-b", "the last one", 50.0);
    db.conn()
        .execute(
            "UPDATE memories SET created_at = created_at - ?1, last_access = last_access - ?1",
            [OLD],
        )
        .unwrap();
    db.think(&ThinkConfig {
        max_triggers: 2,
        ..scoped(Some("ns-b"))
    })
    .unwrap();
    assert_eq!(
        types(&triggers(&db), "ns-b"),
        ["decay_review", "temporal_drift"]
    );
}

/// What speaks of the whole store names no memory and belongs to nobody.
#[test]
fn a_scoped_think_makes_no_store_wide_trigger() {
    let prepare = || {
        let db = store(&["ns-a"]);
        for i in 0..6 {
            db.relate("Hub", &format!("Spoke {i}"), "knows", 1.0)
                .unwrap();
            db.relate("Alice", &format!("Town {i}"), "lives_in", 1.0)
                .unwrap();
        }
        db
    };
    let config = |namespace| ThinkConfig {
        run_consolidation: true,
        min_active_memories: 0,
        ..scoped(namespace)
    };
    let db = prepare();
    db.think(&config(Some("ns-a"))).unwrap();
    let found = triggers(&db);
    assert!(found.iter().all(|(_, of)| !of.is_empty()), "{found:?}");

    let control = prepare();
    control.think(&config(None)).unwrap();
    let store_wide = triggers(&control).iter().filter(|t| t.1.is_empty()).count();
    assert!(store_wide >= 2, "control: there is something to leave out");
}

/// A vocabulary trigger comes from a list that is shared by all namespaces.
#[test]
fn a_scoped_think_makes_no_vocabulary_trigger() {
    let think = |namespace| {
        let db = store(&["ns-a"]);
        db.conn()
            .execute(
                "UPDATE substitution_members SET source = 'user_confirmed'                  WHERE id = (SELECT MIN(id) FROM substitution_members)",
                [],
            )
            .unwrap();
        db.think(&scoped(namespace)).unwrap();
        triggers(&db)
            .iter()
            .any(|(t, _)| t == "gossip_expand_category")
    };
    assert!(!think(Some("ns-a")));
    assert!(think(None), "control");
}

/// The duplicate check also records conflicts, when two memories differ in one
/// word of a kind that excludes the other.
#[test]
fn a_duplicate_check_records_no_conflict_of_another_namespace() {
    let think = |namespace| {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        db.conn()
            .execute_batch(
                "INSERT INTO substitution_categories                      (id, name, conflict_mode, status, created_at, updated_at, hlc, origin_actor)                  VALUES ('kind', 'kind', 'exclusive', 'active', 1, 1, zeroblob(16), 'x');                  INSERT INTO substitution_members                      (id, category_id, token_normalized, token_display, confidence, source,                       status, created_at, updated_at, hlc, origin_actor)                  VALUES ('1', 'kind', 'quaxone', 'quaxone', 0.9, 'x', 'active', 1, 1,                          zeroblob(16), 'x'),                         ('2', 'kind', 'quaxtwo', 'quaxtwo', 0.9, 'x', 'active', 1, 1,                          zeroblob(16), 'x');",
            )
            .unwrap();
        for ns in ["ns-a", "ns-b"] {
            for name in ["quaxone", "quaxtwo"] {
                let text = format!("we store user profiles in {name} for the auth service");
                rec(&db, ns, &text, 1.0);
            }
        }
        db.think(&scoped(namespace)).unwrap();
        conflict_namespaces(&db)
    };
    let (a, both) = (think(Some("ns-a")), think(None));
    assert_eq!(a.len(), 1, "{a:?}");
    assert!(a[0].ends_with("ns-a"), "{a:?}");
    assert_eq!(both.len(), 2, "control: {both:?}");
}

/// The last gate, for a check that does not know the namespace.
#[test]
fn a_trigger_about_another_namespace_is_dropped_whoever_made_it() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let (a, b) = (rec(&db, "ns-a", "one", 1.0), rec(&db, "ns-b", "two", 2.0));
    let make = |rids: &[&String]| crate::types::Trigger {
        trigger_type: "redundancy".into(),
        reason: String::new(),
        urgency: 0.5,
        source_rids: rids.iter().map(|r| r.to_string()).collect(),
        suggested_action: String::new(),
        context: Default::default(),
    };
    let all = vec![make(&[&a]), make(&[&b]), make(&[&a, &b]), make(&[])];
    let kept = crate::triggers::only_in_namespace(&db, all, "ns-a").unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].source_rids, [a]);
}

fn claim(db: &YantrikDB, namespace: &str, relation: &str, object: &str, polarity: i32) -> String {
    let rid = rec(
        db,
        namespace,
        &format!("Alice {relation} {object} {polarity}"),
        object.len() as f32,
    );
    db.ingest_claim(
        "Alice",
        relation,
        object,
        namespace,
        polarity,
        "asserted",
        None,
        None,
        "agent_stated",
        None,
        "high",
        Some(&rid),
        None,
        None,
        1.0,
    )
    .unwrap();
    rid
}

fn conflict_namespaces(db: &YantrikDB) -> Vec<String> {
    let mut of: Vec<String> = db
        .conn()
        .prepare(
            "SELECT c.conflict_type || ' ' || m.namespace FROM conflicts c \
             JOIN memories m ON m.rid = c.memory_a WHERE c.status = 'open'",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    of.sort();
    of
}

/// Each of the four scans: edges, claims, denied claims, shared sources.
#[test]
fn a_scoped_think_records_conflicts_of_that_namespace_only() {
    let prepare = || {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for ns in ["ns-a", "ns-b"] {
            claim(&db, ns, "prefers", "tea", 1);
            claim(&db, ns, "prefers", "coffee", 1);
            claim(&db, ns, "runs", "Initech", 1);
            claim(&db, ns, "runs", "Globex", 1);
            claim(&db, ns, "knows", "Bob", 1);
            claim(&db, ns, "knows", "Bob", -1);
            let source = rec(&db, ns, "a source", 30.0);
            for text in ["first summary", "second summary"] {
                let summary = rec(&db, ns, text, text.len() as f32);
                db.conn()
                    .execute(
                        "INSERT INTO consolidation_members \
                         (consolidation_rid, source_rid, hlc, actor_id) \
                         VALUES (?1, ?2, zeroblob(16), 'x')",
                        [&summary, &source],
                    )
                    .unwrap();
            }
        }
        db
    };
    let db = prepare();
    let result = db.think(&scoped(Some("ns-a"))).unwrap();
    let a = conflict_namespaces(&db);
    assert!(a.iter().all(|c| c.ends_with("ns-a")), "{a:?}");
    assert_eq!(result.conflicts_found, a.len());

    let control = prepare();
    control.think(&scoped(None)).unwrap();
    let both = conflict_namespaces(&control);
    let of_a: Vec<String> = both
        .iter()
        .filter(|c| c.ends_with("ns-a"))
        .cloned()
        .collect();
    assert_eq!(a, of_a, "nothing of ns-a is missed");
    assert_eq!(both.len(), 2 * a.len());
    assert_eq!(a.len(), 4, "{a:?}");
}

#[test]
fn a_scoped_think_dismisses_only_what_touches_the_namespace() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let [a, b, c] = ["ns-a", "ns-b", "ns-c"].map(|ns| rec(&db, ns, ns, 1.0));
    for (id, x, y) in [("ab", &a, &b), ("bc", &b, &c)] {
        db.conn()
            .execute(
                "INSERT INTO conflicts (conflict_id, conflict_type, memory_a, memory_b, \
                 detected_at, detected_by, detection_reason, hlc, origin_actor) \
                 VALUES (?1, 'minor', ?2, ?3, 1.0, 'x', 'x', zeroblob(16), ?4)",
                [id, x, y, db.actor_id()],
            )
            .unwrap();
    }
    let status = |id: &str| db.get_conflict(id).unwrap().unwrap().status;
    db.think(&scoped(Some("ns-a"))).unwrap();
    assert_eq!((&*status("ab"), &*status("bc")), ("dismissed", "open"));
    db.think(&scoped(None)).unwrap();
    assert_eq!(status("bc"), "dismissed");
}

#[test]
fn attribute_claims_are_taken_from_the_namespace_only() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for ns in ["ns-a", "ns-b"] {
        rec(&db, ns, "brand color is blue", 1.0);
        rec(&db, ns, "brand color is green", 2.0);
    }
    db.think(&ThinkConfig {
        extract_attribute_claims: true,
        ..scoped(Some("ns-a"))
    })
    .unwrap();
    let of: Vec<String> = db
        .conn()
        .prepare("SELECT DISTINCT namespace FROM claims WHERE extractor = 'attr_value_v1'")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(of, ["ns-a"]);
}

/// As for the consolidation scope: an empty name is "default", not everything.
#[test]
fn an_empty_scope_is_the_default_namespace() {
    let db = store(&["default", "ns-b"]);
    db.think(&scoped(Some("  "))).unwrap();
    let found = triggers(&db);
    assert!(!types(&found, "default").is_empty());
    assert!(types(&found, "ns-b").is_empty());
}

#[test]
fn a_trigger_step_is_refused_from_another_namespace() {
    type Step = fn(&YantrikDB, &str, Option<&str>) -> crate::error::Result<bool>;
    let steps: [(&str, Step, &str, &str); 4] = [
        (
            "deliver",
            YantrikDB::deliver_trigger_in,
            "pending",
            "delivered",
        ),
        (
            "ack",
            YantrikDB::acknowledge_trigger_in,
            "delivered",
            "acknowledged",
        ),
        ("act", YantrikDB::act_on_trigger_in, "acknowledged", "acted"),
        (
            "dismiss",
            YantrikDB::dismiss_trigger_in,
            "pending",
            "dismissed",
        ),
    ];
    let db = store(&["ns-a", "ns-b"]);
    db.think(&scoped(None)).unwrap();
    let id = db.get_pending_triggers_in(Some("ns-b"), 1).unwrap()[0]
        .trigger_id
        .clone();
    let status = || -> String {
        db.conn()
            .query_row(
                "SELECT status FROM trigger_log WHERE trigger_id = ?1",
                [&id],
                |r| r.get(0),
            )
            .unwrap()
    };
    let ops = || -> i64 {
        db.conn()
            .query_row("SELECT COUNT(*) FROM oplog", [], |r| r.get(0))
            .unwrap()
    };
    for (name, step, from, to) in steps {
        db.conn()
            .execute(
                "UPDATE trigger_log SET status = ?2 WHERE trigger_id = ?1",
                [&id, from],
            )
            .unwrap();
        let before = ops();
        let refused = step(&db, &id, Some("ns-a"));
        assert!(
            matches!(refused, Err(YantrikDbError::InvalidInput(_))),
            "{name}"
        );
        assert_eq!((&*status(), ops()), (from, before), "{name}");
        assert!(!step(&db, "no such id", Some("ns-a")).unwrap(), "{name}");
        assert!(step(&db, &id, Some("ns-b")).unwrap(), "{name}");
        assert_eq!((&*status(), ops()), (to, before + 1), "{name}");
    }

    // Without a namespace nothing is checked, and a trigger that belongs to no
    // namespace can only be reached that way.
    db.conn()
        .execute(
            "UPDATE trigger_log SET status = 'pending' WHERE trigger_id = ?1",
            [&id],
        )
        .unwrap();
    assert!(db.deliver_trigger(&id).unwrap());
    assert!(db.acknowledge_trigger(&id).unwrap());
    assert!(db.act_on_trigger(&id).unwrap());
    db.conn()
        .execute("DELETE FROM trigger_source_rids", [])
        .unwrap();
    db.conn()
        .execute("UPDATE trigger_log SET status = 'pending'", [])
        .unwrap();
    assert!(db.deliver_trigger_in(&id, Some("ns-b")).is_err());
    assert!(db.dismiss_trigger(&id).unwrap());
}

/// The count of writes nobody has looked at is for the whole store. A scan of
/// one namespace must not settle it, or the others are never scanned.
#[test]
fn a_scoped_think_does_not_settle_the_writes_of_others() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for i in 0..5 {
        rec(&db, "ns-b", &format!("note {i}"), i as f32);
    }
    let open = db.maintenance_debt().writes_since_think;
    assert!(open > 0, "precondition");
    db.think(&scoped(Some("ns-a"))).unwrap();
    assert_eq!(db.maintenance_debt().writes_since_think, open);
    assert!(db.maintenance_debt().last_think_at.is_some());
    db.think(&scoped(None)).unwrap();
    assert_eq!(db.maintenance_debt().writes_since_think, 0);
}

/// Patterns are counted over the whole store, and reported once.
#[test]
fn a_scoped_think_mines_no_patterns() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for i in 0..30 {
        db.relate("Initech", &format!("Person {i}"), "employs", 1.0)
            .unwrap();
        rec(&db, "ns-b", &format!("Initech meets Person {i}"), i as f32);
    }
    rec(&db, "ns-a", "Initech is a company", 40.0);
    let config = |namespace| ThinkConfig {
        run_pattern_mining: true,
        ..scoped(namespace)
    };
    let result = db.think(&config(Some("ns-a"))).unwrap();
    assert_eq!(result.patterns_new, 0);
    assert!(db.think(&config(None)).unwrap().patterns_new > 0, "control");
}

/// A claim can name a memory of another namespace. The conflict would be about
/// that memory, so it is not for a scan of the claim's namespace. Nor may such
/// pairs use up the limit.
#[test]
fn a_claim_about_a_memory_of_another_namespace_is_left_alone() {
    let claim_in_a = |db: &YantrikDB, of: &str, subject: &str, fact: (&str, &str, i32)| {
        let (relation, object, polarity) = fact;
        let text = format!("{subject} {relation} {object} {polarity}");
        let rid = rec(db, of, &text, text.len() as f32);
        db.ingest_claim(
            subject,
            relation,
            object,
            "ns-a",
            polarity,
            "asserted",
            None,
            None,
            "agent_stated",
            None,
            "high",
            Some(&rid),
            None,
            None,
            1.0,
        )
        .unwrap();
    };
    for facts in [
        [("works_at", "Initech", 1), ("works_at", "Globex", 1)],
        [("runs", "Initech", 1), ("runs", "Globex", 1)],
        [("runs", "Initech", 1), ("runs", "Initech", -1)],
    ] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        for fact in facts {
            claim_in_a(&db, "ns-b", "Alice", fact);
        }
        db.think(&scoped(Some("ns-a"))).unwrap();
        assert!(conflict_namespaces(&db).is_empty(), "{facts:?}");
        db.think(&scoped(None)).unwrap();
        assert_eq!(conflict_namespaces(&db).len(), 1, "control: {facts:?}");
    }
    for facts in [
        [("runs", "Initech", 1), ("runs", "Globex", 1)],
        [("runs", "Initech", 1), ("runs", "Initech", -1)],
    ] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let crowd = |from: usize| {
            for i in from..from + 8 {
                for fact in facts {
                    claim_in_a(&db, "ns-b", &format!("Person{i}"), fact);
                }
            }
        };
        crowd(0);
        for fact in facts {
            claim_in_a(&db, "ns-a", "Alice", fact);
        }
        crowd(8);
        let found = crate::scan_claim_conflicts_in(&db, Some("ns-a"), 1).unwrap();
        assert_eq!(found.len(), 1, "{facts:?}");
        assert_eq!(found[0].entity.as_deref(), Some("Alice"));
    }
}

/// One side can be the text of a claim. It is in the namespace that states it.
#[test]
fn a_claim_text_counts_as_a_side_in_its_namespace() {
    for scope in ["ns-a", "ns-b", "ns-c"] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let a = rec(&db, "ns-a", "Alice runs Globex", 1.0);
        claim(&db, "ns-b", "runs", "Initech", 1);
        db.conn()
            .execute(
                "INSERT INTO conflicts (conflict_id, conflict_type, memory_a, memory_b,                  detected_at, detected_by, detection_reason, hlc, origin_actor)                  VALUES ('old', 'minor', ?1, 'claim:Alice:runs:Initech', 1.0, 'x', 'x',                          zeroblob(16), ?2)",
                [&a, db.actor_id()],
            )
            .unwrap();
        db.think(&scoped(Some(scope))).unwrap();
        let status = db.get_conflict("old").unwrap().unwrap().status;
        let want = if scope == "ns-c" { "open" } else { "dismissed" };
        assert_eq!(status, want, "{scope}");
    }
}

/// An empty name means "default" in every call that takes a namespace here.
#[test]
fn an_empty_name_means_default_everywhere() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for ns in ["default", "ns-b"] {
        for (relation, object) in [
            ("prefers", "tea"),
            ("prefers", "coffee"),
            ("runs", "Initech"),
            ("runs", "Globex"),
        ] {
            claim(&db, ns, relation, object, 1);
        }
    }
    assert_eq!(
        crate::scan_conflicts_in(&db, Some(""), 50).unwrap().len(),
        1
    );
    assert_eq!(
        crate::scan_claim_conflicts_in(&db, Some(" "), 50)
            .unwrap()
            .len(),
        1
    );
    assert!(conflict_namespaces(&db)
        .iter()
        .all(|c| c.ends_with("default")));

    let db = store(&["default", "ns-b"]);
    db.think(&scoped(None)).unwrap();
    let listed = db.get_pending_triggers_in(Some(""), 100).unwrap();
    assert!(!listed.is_empty());
    assert_eq!(
        listed.len(),
        db.get_pending_triggers_in(Some("default"), 100)
            .unwrap()
            .len()
    );
    assert!(db
        .deliver_trigger_in(&listed[0].trigger_id, Some(""))
        .unwrap());
}

/// The two scopes are independent of each other.
#[test]
fn the_scan_and_the_consolidation_can_have_different_scopes() {
    let db = store(&["ns-a", "ns-b"]);
    let result = db
        .think(&ThinkConfig {
            run_consolidation: true,
            consolidation_namespace: Some("ns-b".into()),
            min_active_memories: 0,
            ..scoped(Some("ns-a"))
        })
        .unwrap();
    assert_eq!(result.consolidation_count, 1);
    let merged: String = db
        .conn()
        .query_row(
            "SELECT DISTINCT namespace FROM memories WHERE consolidation_status = 'consolidated'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(merged, "ns-b");
    assert!(types(&triggers(&db), "ns-b").is_empty());
}

/// A store-wide query has to stay the same text. Even a condition that is
/// always true changed the plan, and with it the rows behind a `LIMIT`.
#[test]
fn without_a_namespace_the_queries_are_unchanged() {
    use crate::conflict::{and_namespace, with_namespace};
    assert_eq!(and_namespace(None, "namespace = ?1"), "");
    assert_eq!(
        and_namespace(Some("x"), "namespace = ?1"),
        " AND namespace = ?1"
    );
    assert_eq!(with_namespace(&[&1], &None).len(), 1);
    assert_eq!(with_namespace(&[&1], &Some("x")).len(), 2);
}

/// The claim scans read a limited number of pairs. Those of a neighbour must
/// not take the place of the one that was asked for.
#[test]
fn conflicts_of_neighbours_do_not_use_up_the_limit() {
    for denied in [false, true] {
        let db = YantrikDB::new(":memory:", 8).unwrap();
        let pair = |ns: &str, subject: &str| {
            let (objects, polarity) = if denied {
                (["Bob", "Bob"], [1, -1])
            } else {
                (["Initech", "Globex"], [1, 1])
            };
            for (object, polarity) in objects.into_iter().zip(polarity) {
                let text = format!("{subject} runs {object} {polarity}");
                let rid = rec(&db, ns, &text, text.len() as f32);
                db.ingest_claim(
                    subject,
                    "runs",
                    object,
                    ns,
                    polarity,
                    "asserted",
                    None,
                    None,
                    "manual",
                    None,
                    "high",
                    Some(&rid),
                    None,
                    None,
                    1.0,
                )
                .unwrap();
            }
        };
        let crowd = |from: usize| {
            for i in from..from + 8 {
                pair("ns-b", &format!("Person{i}"));
            }
        };
        crowd(0);
        pair("ns-a", "Alice");
        crowd(8);
        let found = crate::scan_claim_conflicts_in(&db, Some("ns-a"), 1).unwrap();
        assert_eq!(found.len(), 1, "denied={denied}");
        assert!(conflict_namespaces(&db)[0].ends_with("ns-a"));
    }
}
