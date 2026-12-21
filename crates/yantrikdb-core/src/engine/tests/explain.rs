//! v0.13.1 explain surface (co-iteration wheel 2, spec locked with
//! hermes 2026-08-06). What these tests pin, in the spec's words:
//! the pool is snapshotted where admission can be judged (not just
//! survivors), every row carries the stable rid, lane admission is a
//! SET distinct from numeric contributions, and a lane that never ran
//! says so with its precondition — never an ambiguous zero.

use super::*;
use helpers::empty_meta;

fn seeded_db() -> YantrikDB {
    let db = YantrikDB::with_default(":memory:").unwrap();
    for i in 0..30 {
        db.record_text(
            &format!("Taylor reports to Grace on the platform team, memo {i}"),
            "semantic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    for i in 0..10 {
        db.record_text(
            &format!("unrelated note about the quarterly budget, revision {i}"),
            "semantic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    db
}

#[test]
fn explain_pool_is_a_superset_of_results_and_marks_selection() {
    let db = seeded_db();
    let (results, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();

    assert_eq!(explain.retrieval_limits.requested_top_k, 5);
    assert_eq!(explain.retrieval_limits.requested_candidates, 100);
    assert_eq!(explain.retrieval_limits.index_len, 40);
    assert_eq!(explain.retrieval_limits.fetch_k, 40);
    assert!(!explain.retrieval_limits.has_post_filters);
    assert!(!explain.retrieval_limits.cap_bound);

    assert!(!results.is_empty(), "seeded corpus must return results");
    assert!(
        explain.pool.len() >= results.len(),
        "the pool is the set that ENTERS selection — it cannot be \
         smaller than what survived it"
    );
    let pool_rids: std::collections::HashSet<&str> =
        explain.pool.iter().map(|p| p.rid.as_str()).collect();
    for r in &results {
        assert!(
            pool_rids.contains(r.rid.as_str()),
            "every returned rid must appear in the pool"
        );
    }
    let selected: Vec<&str> = explain
        .pool
        .iter()
        .filter(|p| p.selected)
        .map(|p| p.rid.as_str())
        .collect();
    let result_rids: std::collections::HashSet<&str> =
        results.iter().map(|r| r.rid.as_str()).collect();
    assert_eq!(
        selected.len(),
        result_rids.len(),
        "selected marks exactly the survivors"
    );
    for rid in selected {
        assert!(result_rids.contains(rid));
    }
}

/// #430: a pool row must say why it sits where it does — its final
/// composite score under the name consumers look up, the contributions
/// that produced it, and the lane factors. Written against the
/// serialized surface on purpose: before the fix, `score` read as
/// null and the breakdown keys were absent entirely, which is the
/// exact shape the issue reported.
#[test]
fn explain_pool_rows_carry_score_contributions_and_factors() {
    let db = seeded_db();
    let (results, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();

    let json = serde_json::to_value(&explain).unwrap();
    let pool = json["pool"]
        .as_array()
        .expect("pool serializes as an array");
    assert!(!pool.is_empty(), "seeded corpus produces a pool");
    for row in pool {
        let score = row["score"]
            .as_f64()
            .expect("pool row carries a numeric score (#430: it read as null)");
        assert!(score.is_finite(), "pool score is a real number: {row}");
        let contributions = row["contributions"]
            .as_object()
            .expect("pool row carries its contributions (#430)");
        for key in [
            "similarity",
            "decay",
            "recency",
            "importance",
            "graph_proximity",
        ] {
            assert!(
                contributions[key].is_number(),
                "contributions.{key} present: {row}"
            );
        }
        for key in [
            "keyword_boost",
            "policy_multiplier",
            "agreement_multiplier",
            "graph_multiplier",
            "query_valence_boost",
            "valence_lane_lift",
            "lexical_rescue_lift",
            "pack_trust_multiplier",
            "selective_match_delta",
            "keyword_reserve_delta",
            "representation_multiplier",
        ] {
            assert!(row[key].is_number(), "pool row carries {key}: {row}");
        }
        // The factors are multipliers/addends with neutral floors:
        // a factor below its floor would mean the breakdown discounts
        // a row the algebra never discounted.
        assert!(row["policy_multiplier"].as_f64().unwrap() >= 1.0);
        assert!(row["agreement_multiplier"].as_f64().unwrap() >= 1.0);
        assert!(row["graph_multiplier"].as_f64().unwrap() >= 1.0);
        assert!(row["keyword_boost"].as_f64().unwrap() >= 0.0);
        assert!(
            row["contributions_complete"].is_boolean() && row["unitemized_lanes"].is_array(),
            "a row says whether its breakdown is the whole score: {row}"
        );
        assert!(
            row.get("valence_multiplier").is_none(),
            "the query-valence boost keeps its own name, apart from the \
             valence lane's lift: {row}"
        );
        // score_q remains the quantized form of the same score.
        let q = row["score_q"].as_f64().unwrap();
        assert!(
            (q - score).abs() <= 1e-6,
            "score_q is score at ranking resolution: {q} vs {score}"
        );
    }
    assert!(
        pool.iter()
            .any(|p| p["policy_multiplier"].as_f64().unwrap() > 1.0),
        "the policy factor engages somewhere in a real pool"
    );

    // Consistency: a returned hit and its pool row are the same scored
    // object seen twice, so the pool breakdown must equal the hit's
    // own reported numbers exactly — no recomputation to drift.
    assert!(!results.is_empty());
    for r in &results {
        let row = pool
            .iter()
            .find(|p| p["rid"] == r.rid)
            .expect("every hit has a pool row");
        assert_eq!(row["score"].as_f64().unwrap(), r.score);
        let c = &row["contributions"];
        assert_eq!(
            c["similarity"].as_f64().unwrap(),
            r.scores.contributions.similarity
        );
        assert_eq!(c["decay"].as_f64().unwrap(), r.scores.contributions.decay);
        assert_eq!(
            c["recency"].as_f64().unwrap(),
            r.scores.contributions.recency
        );
        assert_eq!(
            c["importance"].as_f64().unwrap(),
            r.scores.contributions.importance
        );
        assert_eq!(
            c["graph_proximity"].as_f64().unwrap(),
            r.scores.contributions.graph_proximity
        );
        assert_eq!(
            row["query_valence_boost"].as_f64().unwrap(),
            r.scores.valence_multiplier
        );
    }

    // The keyword lane's boost and the two-lane agreement multiplier
    // must be visible on the rows they touched: with the whole corpus
    // in the vector pool, an FTS-matched row got both.
    assert!(
        pool.iter()
            .any(|p| p["keyword_boost"].as_f64().unwrap() > 0.0),
        "an FTS-matched pool row shows its keyword boost"
    );
    assert!(
        pool.iter()
            .any(|p| p["agreement_multiplier"].as_f64().unwrap() > 1.0),
        "a row two lanes surfaced shows its agreement multiplier"
    );
}

/// #430, graph side: with expansion on, a row the graph lane lifted
/// shows the multiplier that lifted it. Seeded the way the graph
/// recall tests seed: explicit entities and links, because the
/// bundled-embedder corpus above never engages the lane.
#[test]
fn explain_pool_graph_multiplier_visible_with_expansion() {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    let r1 = db
        .record(
            "Alice discussed the project plan",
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
        )
        .unwrap();
    let r2 = db
        .record(
            "Bob reviewed the code",
            "episodic",
            0.5,
            0.0,
            604800.0,
            &empty_meta(),
            &vec_seed(5.0, 8),
            "default",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    db.relate("Alice", "Bob", "knows", 1.0).unwrap();
    db.link_memory_entity(&r1, "Alice").unwrap();
    db.link_memory_entity(&r2, "Bob").unwrap();

    let (_, explain) = db
        .recall_explained(
            &vec_seed(1.0, 8),
            10,
            None,
            None,
            false,
            true, // expand_entities
            Some("What is Alice working on?"),
            true, // skip_reinforce
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();

    assert_ne!(explain.lanes["graph"].status, "never_ran");
    let alice = explain
        .pool
        .iter()
        .find(|p| p.rid == r1)
        .expect("the Alice memory is in the pool");
    assert!(
        alice.lanes_admitted.iter().any(|l| l == "graph"),
        "the graph lane admitted/lifted the Alice row: {alice:?}"
    );
    assert!(
        alice.graph_multiplier > 1.0,
        "the graph-lifted row shows the multiplier that lifted it: {alice:?}"
    );
}

#[test]
fn explain_rows_carry_rid_lanes_and_ranks() {
    let db = seeded_db();
    let (_, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();

    for (i, row) in explain.pool.iter().enumerate() {
        assert!(!row.rid.is_empty(), "stable rid on every explain row");
        assert!(
            !row.lanes_admitted.is_empty(),
            "every pooled candidate was admitted by SOME lane: {row:?}"
        );
        assert_eq!(
            row.rank_post_fusion, i,
            "post-fusion rank is the pool's comparator order"
        );
    }
    // The pre-fusion ranks are a permutation of the pool positions.
    let mut pre: Vec<usize> = explain.pool.iter().map(|p| p.rank_pre_fusion).collect();
    pre.sort_unstable();
    assert_eq!(pre, (0..explain.pool.len()).collect::<Vec<_>>());
    assert!(!explain.comparator.is_empty());
    assert!(
        explain.score_algebra.contains("do NOT sum"),
        "the algebra must refuse the invalid derivation by name"
    );
}

#[test]
fn never_ran_lanes_name_their_precondition() {
    let db = seeded_db();
    // expand_entities=false → the graph lane must report never_ran with
    // the flag named, NOT an ambiguous zero.
    let (_, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();
    let graph = &explain.lanes["graph"];
    assert_eq!(graph.status, "never_ran");
    assert_eq!(graph.reason.as_deref(), Some("expand_entities=false"));

    // Neutral query → valence scan names the neutral band.
    let valence = &explain.lanes["valence_scan"];
    assert_eq!(valence.status, "never_ran");
    assert!(valence.reason.as_deref().unwrap().contains("neutral band"));

    // The FTS lane ran (query text present, keywords extractable).
    let fts = &explain.lanes["fts"];
    assert_eq!(fts.status, "ran", "keyword query over seeded text: {fts:?}");
    assert!(explain.bm25_near_best_fraction.is_some());

    // With expand_entities=true the graph lane must not report never_ran.
    let (_, explain2) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, true, true)
        .unwrap();
    assert_ne!(explain2.lanes["graph"].status, "never_ran");
}

#[test]
fn explain_skip_reinforce_leaves_access_counts_alone() {
    let db = seeded_db();
    let before: Vec<(String, u32)> = {
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT rid, access_count FROM memories ORDER BY rid")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    let _ = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();
    let after: Vec<(String, u32)> = {
        let conn = db.conn();
        let mut stmt = conn
            .prepare("SELECT rid, access_count FROM memories ORDER BY rid")
            .unwrap();
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    };
    assert_eq!(
        before, after,
        "an explain probe observes the store; it must not mutate it"
    );
}

/// Item 9 (2026-12 perf plan): the one recall pipeline times its own
/// stages. The explain report carries this call's times, the stages tile
/// the call (their sum is `total`), and the same timers accumulate into
/// `stats()` since boot. Replaces the deleted `recall_profiled` copy.
#[test]
fn explain_and_stats_carry_stage_timers() {
    let db = seeded_db();
    let before = db.stats(None).unwrap();
    let (_, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();
    let s = &explain.stage_ms;
    for key in [
        "setup",
        "vector_search",
        "cache_score",
        "importance_fallback",
        "event_universe",
        "namespace_lane",
        "fts",
        "claims",
        "valence",
        "lexical_rescue",
        "graph",
        "packs",
        "superseded",
        "rank",
        "explain",
        "select",
        "hydrate",
        "snippets",
        "side_effects",
        "stamp",
        "total",
    ] {
        let v = *s
            .get(key)
            .unwrap_or_else(|| panic!("stage {key} missing: {s:?}"));
        assert!(v >= 0.0 && v.is_finite(), "{key} = {v}");
    }
    let sum: f64 = s
        .iter()
        .filter(|(k, _)| *k != "total")
        .map(|(_, v)| v)
        .sum();
    assert!(
        (sum - s["total"]).abs() < 1e-6,
        "stages must tile the call: {s:?}"
    );
    assert!(s["total"] > 0.0);

    let after = db.stats(None).unwrap();
    assert_eq!(
        after.recall_stage_calls_since_boot,
        before.recall_stage_calls_since_boot + 1
    );
    let grew = after.recall_stage_ms_since_boot["vector_search"]
        - before
            .recall_stage_ms_since_boot
            .get("vector_search")
            .copied()
            .unwrap_or(0.0);
    assert!(grew >= 0.0);
    assert!(
        (after.recall_stage_ms_since_boot["fts"]
            - before.recall_stage_ms_since_boot["fts"]
            - s["fts"])
            .abs()
            < 1e-6,
        "stats totals add exactly this call's stage times"
    );
}

// ---- #430 fix round: every lane that moves a score leaves a stamp ----
//
// The first cut stamped the keyword boost and the graph and agreement
// multipliers, and a 300-query check over a LongMemEval store found
// about a fifth of returned hits still did not recompose, with nothing
// on the row saying so: the keyword reserve, lexical rescue and the
// selective-match rule had each moved the score after admission. The
// fixtures below drive one row through each of those lanes (plus the
// valence scan, a mounted pack and the synthesis representation
// preference, which are the same shape) with explicit vectors, because
// a bundled-embedder corpus small enough to seed puts every record in
// the vector pool and none of these lanes ever admits anything.
//
// Each fixture also asserts the whole pool recomposes. That is the
// part with teeth: dropping any one stamp, or feeding the policy
// multiplier a wrong input, leaves a row whose factors no longer land
// on its score.

const EXPLAIN_DIM: usize = 16;

/// A unit vector whose cosine with `e0` is `c`, with the rest of its
/// length on one other axis so fixtures stay deterministic without a
/// random tail.
fn cos_vec(c: f32, slot: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; EXPLAIN_DIM];
    v[0] = c;
    v[1 + (slot % (EXPLAIN_DIM - 1))] = (1.0 - c * c).max(0.0).sqrt();
    v
}

fn explain_input(text: &str, importance: f64, valence: f64, embedding: Vec<f32>) -> RecordInput {
    RecordInput {
        idempotency_key: None,
        created_at: None,
        text: text.to_string(),
        memory_type: "semantic".to_string(),
        importance,
        valence,
        half_life: 604800.0,
        metadata: serde_json::json!({}),
        embedding,
        namespace: "default".to_string(),
        certainty: 0.8,
        domain: "general".to_string(),
        source: "user".to_string(),
        emotional_state: None,
    }
}

/// `n` records at cosine `c` that match no query these tests ask.
/// Default importance on purpose: the importance fallback wants 0.7 on
/// a small store, so fillers can crowd the vector pool without any
/// other lane picking them up.
fn crowd(n: usize, c: f32) -> Vec<RecordInput> {
    (0..n)
        .map(|i| {
            explain_input(
                &format!("routine logistics note {i} about assorted chores"),
                0.5,
                0.0,
                cos_vec(c, i),
            )
        })
        .collect()
}

fn explain_recall(
    db: &YantrikDB,
    top_k: usize,
    expand_entities: bool,
    query_text: Option<&str>,
) -> (Vec<RecallResult>, crate::types::RecallExplain) {
    let mut q = vec![0.0f32; EXPLAIN_DIM];
    q[0] = 1.0;
    db.recall_explained(
        &q,
        top_k,
        None,
        None,
        false,
        expand_entities,
        query_text,
        true,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .unwrap()
}

fn pool_row<'a>(
    explain: &'a crate::types::RecallExplain,
    rid: &str,
) -> &'a crate::types::ExplainPoolRow {
    explain
        .pool
        .iter()
        .find(|p| p.rid == rid)
        .unwrap_or_else(|| panic!("{rid} missing from the pool: {:?}", explain.pool))
}

/// Every row, not just the one the fixture was built for. A stamp that
/// goes missing usually breaks a neighbour first.
fn assert_pool_recomposes(explain: &crate::types::RecallExplain, what: &str) {
    assert!(!explain.pool.is_empty(), "{what}: empty pool");
    for row in &explain.pool {
        assert!(
            row.score_recomposes(),
            "{what}: {} does not recompose, factors give {} against score {} \
             (lanes {:?}, row {row:?})",
            row.rid,
            row.recomposed_score(),
            row.score,
            row.lanes_admitted
        );
        assert!(
            row.contributions_complete && row.unitemized_lanes.is_empty(),
            "{what}: {} recomposes, so the snapshot must say so: {row:?}",
            row.rid
        );
    }
}

/// The keyword lane's boost on a row it ADMITTED, which is a different
/// site from the boost on a row already in the pool. Thirty records at
/// cosine 0.95 fill the twenty-candidate fetch, so the only record
/// carrying the query term cannot arrive any other way.
#[test]
fn explain_fts_admitted_row_carries_its_keyword_boost() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(30, 0.95);
    inputs.push(explain_input(
        "the zephyrquill sits in the top drawer",
        0.5,
        0.0,
        cos_vec(0.30, 3),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    let target = &rids[30];

    let (_, explain) = explain_recall(&db, 1, false, Some("zephyrquill"));
    let row = pool_row(&explain, target);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "fts")
            && !row.lanes_admitted.iter().any(|l| l == "vector"),
        "the fixture only means anything if FTS admitted the row: {row:?}"
    );
    assert!(
        row.keyword_boost > 0.0,
        "an FTS-admitted row shows the boost summed into its score: {row:?}"
    );
    assert_pool_recomposes(&explain, "fts admission");
}

/// The same distinction for the graph lane: a row the lane admits gets
/// `graph_mult(proximity)` folded into its composite, where a row
/// already in the pool gets the evidence-discounted multiplier. The
/// earlier graph test only ever saw the second one.
#[test]
fn explain_graph_admitted_row_carries_its_graph_multiplier() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(30, 0.95);
    inputs.push(explain_input(
        "Alice discussed the project plan",
        0.5,
        0.0,
        cos_vec(0.99, 1),
    ));
    inputs.push(explain_input(
        "Bob reviewed the code",
        0.5,
        0.0,
        cos_vec(0.30, 2),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    let (alice, bob) = (&rids[30], &rids[31]);
    db.relate("Alice", "Bob", "knows", 1.0).unwrap();
    db.link_memory_entity(alice, "Alice").unwrap();
    db.link_memory_entity(bob, "Bob").unwrap();

    let (_, explain) = explain_recall(&db, 1, true, Some("Alice"));
    let row = pool_row(&explain, bob);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "graph")
            && !row.lanes_admitted.iter().any(|l| l == "vector")
            && !row.lanes_admitted.iter().any(|l| l == "fts"),
        "the fixture only means anything if the graph lane admitted the row: {row:?}"
    );
    assert!(
        row.graph_multiplier > 1.0,
        "a graph-admitted row shows the multiplier folded into its composite: {row:?}"
    );
    assert_pool_recomposes(&explain, "graph admission");
}

/// The policy multiplier must be fed the row's own similarity, decay,
/// recency and importance. An aged, important record keeps those four
/// far enough apart that swapping or substituting any of them moves
/// the answer, which a fresh record at default importance does not:
/// decay and recency both sit near their ceilings there, so a wrong
/// input hides inside the rounding.
#[test]
fn explain_policy_multiplier_uses_the_rows_own_inputs() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut aged = explain_input("an old and important fact", 0.9, 0.0, cos_vec(0.80, 1));
    aged.created_at = Some(crate::time::now_secs() - 14.0 * 86_400.0);
    let mut inputs = vec![aged];
    inputs.extend(crowd(5, 0.40));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();

    let (results, explain) = explain_recall(&db, 5, false, None);
    let row = pool_row(&explain, &rids[0]);
    let hit = results
        .iter()
        .find(|r| r.rid == rids[0])
        .expect("the aged record returns, so its breakdown is readable");
    let s = &hit.scores;
    // The fixture's own precondition, stated rather than hoped for.
    assert!(
        (s.decay - s.recency).abs() > 0.05
            && (s.similarity - s.importance).abs() > 0.05
            && s.recency < 0.3,
        "inputs must be far apart or this test proves nothing: {s:?}"
    );
    let weights = db.load_learned_weights().unwrap();
    let policy = |sim, decay, recency, imp| {
        crate::scoring::adaptive_policy_multiplier(sim, decay, recency, imp, &weights)
    };
    assert_eq!(
        row.policy_multiplier,
        policy(s.similarity, s.decay, s.recency, s.importance),
        "the pool reports the factor the composite was built with"
    );
    for (name, wrong) in [
        (
            "decay and recency swapped",
            policy(s.similarity, s.recency, s.decay, s.importance),
        ),
        (
            "similarity for importance",
            policy(s.similarity, s.decay, s.recency, s.similarity),
        ),
        (
            "importance for similarity",
            policy(s.importance, s.decay, s.recency, s.importance),
        ),
        (
            "no similarity",
            policy(0.0, s.decay, s.recency, s.importance),
        ),
        (
            "fresh instead of aged",
            policy(s.similarity, 1.0, 1.0, s.importance),
        ),
    ] {
        assert!(
            (row.policy_multiplier - wrong).abs() > 1e-6,
            "{name} would have to change the reported factor, or the \
             assertion above cannot catch it: {} against {wrong}",
            row.policy_multiplier
        );
    }
    assert_pool_recomposes(&explain, "policy inputs");
}

/// Keyword slot reservation overwrites a score with `cutoff + epsilon`
/// rather than adding to it, so the row carries what the overwrite
/// added. This was the largest single reason hits did not recompose.
#[test]
fn explain_keyword_reserved_row_carries_the_reserve_delta() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(10, 0.95);
    inputs.push(explain_input(
        "the zephyrquill sits in the top drawer",
        0.5,
        0.0,
        cos_vec(0.20, 3),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();

    let (_, explain) = explain_recall(&db, 3, false, Some("zephyrquill"));
    let row = pool_row(&explain, &rids[10]);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "keyword_reserve"),
        "the fixture only means anything if the reserve lifted the row: {row:?}"
    );
    assert!(
        row.keyword_reserve_delta > 0.0,
        "a reserved row says what the overwrite added: {row:?}"
    );
    assert_pool_recomposes(&explain, "keyword reserve");
}

/// The selective-match rule replaces a score outright in its floor
/// form, and lane agreement multiplies the result afterwards, so the
/// delta has to be composed at the rule's own insertion point. The
/// mode is set for this thread rather than read from the process
/// tuning, which another test's environment could have changed.
#[test]
fn explain_selective_match_row_carries_the_rule_delta() {
    use crate::base::tuning::SelectiveMode;
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = vec![
        explain_input("the zephyr quokka ledger entry", 0.5, 0.0, cos_vec(0.30, 1)),
        explain_input("a closely related paraphrase", 0.5, 0.0, cos_vec(0.90, 2)),
    ];
    inputs.extend(crowd(30, 0.50));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();

    for mode in [SelectiveMode::Floor, SelectiveMode::Lift] {
        crate::engine::selective::SELECTIVE_IN_THIS_THREAD
            .with(|c| c.set(Some((mode, mode.default_rho()))));
        let (_, explain) = explain_recall(&db, 5, false, Some("zephyr quokka"));
        crate::engine::selective::SELECTIVE_IN_THIS_THREAD.with(|c| c.set(None));
        let row = pool_row(&explain, &rids[0]);
        assert!(
            row.lanes_admitted.iter().any(|l| l == "selective_match"),
            "{mode:?}: the fixture only means anything if the rule raised the row: {row:?}"
        );
        assert!(
            row.selective_match_delta > 0.0,
            "{mode:?}: a raised row says what the rule added: {row:?}"
        );
        assert_pool_recomposes(&explain, "selective match");
    }
}

/// Lexical rescue. Twelve records match both query terms, which is
/// enough that the keyword lane keeps its AND query in every phase and
/// never falls back to OR, so a record matching one term at default
/// importance is invisible to it. The rescue lane's OR sweep is the
/// only door left, and it only opens while the pool's best score is
/// weak, which is why the crowd sits at cosine 0.45.
#[test]
fn explain_lexical_rescue_row_carries_its_admission_lift() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(45, 0.45);
    for i in 0..12 {
        inputs.push(explain_input(
            &format!("zephyr quokka record {i} with plain words"),
            0.5,
            0.0,
            cos_vec(0.20, i),
        ));
    }
    inputs.push(explain_input(
        "a zephyr crossed the yard that evening",
        0.5,
        0.0,
        cos_vec(0.35, 5),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();

    let (_, explain) = explain_recall(&db, 1, false, Some("zephyr quokka"));
    let row = pool_row(&explain, &rids[57]);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "lexical_rescue"),
        "the fixture only means anything if the rescue lane admitted the row: {row:?}"
    );
    assert_eq!(
        row.lexical_rescue_lift,
        crate::scoring::lane_lift_mult(0.5),
        "the row carries the lift the lane applied, not an approximation of it"
    );
    assert!(
        row.lexical_rescue_lift > 1.0 && row.keyword_boost == 0.0,
        "{row:?}"
    );
    assert_pool_recomposes(&explain, "lexical rescue");
}

/// The valence scan's admission lift, kept apart from the query-valence
/// boost inside the composite. Both multiply this row, they differ by
/// an order of magnitude, and the first cut of this surface reported
/// only the second one under a name that read like the first.
#[test]
fn explain_valence_admitted_row_separates_lift_from_query_boost() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(30, 0.95);
    inputs.push(explain_input(
        "the afternoon the whole family came home",
        0.6,
        0.9,
        cos_vec(0.30, 4),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();

    let (_, explain) = explain_recall(&db, 1, false, Some("happiest"));
    let row = pool_row(&explain, &rids[30]);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "valence_scan")
            && !row.lanes_admitted.iter().any(|l| l == "vector"),
        "the fixture only means anything if the valence scan admitted the row: {row:?}"
    );
    assert_eq!(
        row.valence_lane_lift,
        crate::scoring::lane_lift_mult(0.9 * 0.6),
        "the admission lift, exactly as applied"
    );
    assert_eq!(
        row.query_valence_boost,
        crate::scoring::query_valence_boost(0.9, 1.0),
        "the query-valence boost inside the composite, under its own name"
    );
    assert!(
        row.query_valence_boost > row.valence_lane_lift,
        "two different factors, and the row must not conflate them: {row:?}"
    );
    assert_pool_recomposes(&explain, "valence admission");
}

/// The synthesis representation preference runs after the reserve, so
/// it was the last thing to move a score before the snapshot and the
/// easiest one to forget. The scoring cache carries the labels the
/// preference reads, so the fixture sets them there directly rather
/// than building a synthesis record to get them.
#[test]
fn explain_representation_preference_is_stamped() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    let mut inputs = crowd(6, 0.60);
    inputs.push(explain_input(
        "shared project chronology",
        0.5,
        0.0,
        cos_vec(0.80, 1),
    ));
    let rids = db.record_batch(&inputs).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    {
        let mut cache = db.scoring_cache.write();
        let row = cache.get_mut(&rids[6]).expect("cached");
        row.synthesis_state = Some("verified".to_string());
        row.synthesis_granularity = Some("rollup".to_string());
        row.synthesis_axis = Some("contributed".to_string());
    }

    let (_, explain) = explain_recall(
        &db,
        5,
        false,
        Some("Give me an overview of what I brought up"),
    );
    let row = pool_row(&explain, &rids[6]);
    assert!(
        (row.representation_multiplier - 1.06 * 1.04).abs() < 1e-12,
        "granularity and axis both matched, so the row carries the \
         combined preference: {row:?}"
    );
    assert_pool_recomposes(&explain, "representation preference");
}

/// A pack row's composite is discounted by the pack's trust tier
/// before it ever reaches the host pool. That discount is below 1.0
/// and lives in the collector, so without a stamp every pack row in
/// every explain pool would fail to recompose by 15 to 40 percent.
#[test]
fn explain_pack_row_carries_its_trust_tier() {
    use crate::engine::pack::{PackEmbedder, PackManifest};

    struct FixedEmbedder;
    impl crate::types::Embedder for FixedEmbedder {
        fn embed(&self, _text: &str) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(cos_vec(1.0, 0))
        }
        fn dim(&self) -> usize {
            EXPLAIN_DIM
        }
        fn fingerprint(&self) -> Option<String> {
            Some("explain-test".to_string())
        }
        fn name(&self) -> Option<String> {
            Some("fixed".to_string())
        }
    }

    let dir = std::env::temp_dir().join(format!("ydb-explain-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pack_path = dir.join("p.ydbpack");
    let pack_rids;
    {
        let mut src = YantrikDB::new(dir.join("src.db").to_str().unwrap(), EXPLAIN_DIM).unwrap();
        src.set_embedder(Box::new(FixedEmbedder)).unwrap();
        pack_rids = src
            .record_batch(&[
                explain_input("pack row about the same topic", 0.5, 0.0, cos_vec(0.99, 1)),
                explain_input("second pack row", 0.5, 0.0, cos_vec(0.95, 2)),
            ])
            .unwrap();
        src.adopt_embedder_identity().unwrap();
        let manifest = PackManifest {
            name: "explain".into(),
            version: "1.0.0".into(),
            origin: "test/explain".into(),
            description: None,
            embedder: PackEmbedder {
                name: Some("fixed".into()),
                digest: Some("explain-test".into()),
                dim: EXPLAIN_DIM,
            },
            content_digest: None,
            corpus_rows: 0,
            namespace: None,
            publisher_pubkey: None,
            signature: None,
            constitution: vec![],
            coverage: vec![],
            recommended_top_k: None,
            recommended_min_similarity: None,
            reembedded_from: None,
        };
        src.seal_pack(pack_path.to_str().unwrap(), &manifest, None)
            .unwrap();
    }
    let mut host = YantrikDB::new(dir.join("host.db").to_str().unwrap(), EXPLAIN_DIM).unwrap();
    host.set_embedder(Box::new(FixedEmbedder)).unwrap();
    host.record_batch(&crowd(10, 0.60)).unwrap();
    host.search_state.load().vec_index.compact().unwrap();
    host.adopt_embedder_identity().unwrap();
    host.mount_pack(pack_path.to_str().unwrap()).unwrap();

    let (_, explain) = explain_recall(&host, 10, false, Some("topic"));
    let row = pool_row(&explain, &pack_rids[0]);
    assert!(
        row.lanes_admitted.iter().any(|l| l == "pack"),
        "the fixture only means anything with a pack row in the pool: {row:?}"
    );
    assert!(
        row.pack_trust_multiplier < 1.0,
        "an unsigned pack discounts its rows, and the row says by how much: {row:?}"
    );
    assert_pool_recomposes(&explain, "pack trust tier");
    drop(host);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Completeness is computed, so it has to be able to say no. A row
/// whose score moved without a stamp must not read as itemized, which
/// is the whole point of the flag: the next lane somebody adds should
/// break this surface loudly rather than quietly.
#[test]
fn explain_completeness_refuses_an_unstamped_score() {
    let db = YantrikDB::new(":memory:", EXPLAIN_DIM).unwrap();
    db.record_batch(&crowd(6, 0.80)).unwrap();
    db.search_state.load().vec_index.compact().unwrap();
    let (_, explain) = explain_recall(&db, 5, false, None);
    let mut row = explain.pool[0].clone();
    assert!(row.contributions_complete && row.score_recomposes());

    row.score *= 1.2;
    assert!(
        !row.score_recomposes(),
        "a fifth added by nobody is not a breakdown: {row:?}"
    );
    // Rounding is not a lane. The tolerance has to absorb the last
    // bits a stamped delta can move, or honest rows would flag.
    let mut rounded = explain.pool[0].clone();
    rounded.score += 1e-12;
    assert!(rounded.score_recomposes());
}

/// Pre-#430 explain JSON must still parse (spranab, PR 446 second
/// review): the fifteen fields this PR added to `ExplainPoolRow`
/// carry serde defaults, with 1.0 as the neutral value for the
/// multipliers, so a saved report from before the release — gate
/// baselines, captures — deserializes instead of failing on the
/// first missing key.
#[test]
fn old_explain_json_without_new_pool_fields_still_parses() {
    let db = seeded_db();
    let (_, explain) = db
        .recall_text_explained("Who does Taylor report to?", 5, None, false, true)
        .unwrap();
    let row = &explain.pool[0];
    let mut value = serde_json::to_value(row).unwrap();
    let obj = value.as_object_mut().unwrap();
    for key in [
        "score",
        "contributions",
        "keyword_boost",
        "policy_multiplier",
        "agreement_multiplier",
        "graph_multiplier",
        "query_valence_boost",
        "valence_lane_lift",
        "lexical_rescue_lift",
        "pack_trust_multiplier",
        "selective_match_delta",
        "keyword_reserve_delta",
        "representation_multiplier",
        "contributions_complete",
        "unitemized_lanes",
    ] {
        assert!(obj.remove(key).is_some(), "new field {key} not serialized");
    }
    let parsed: crate::types::ExplainPoolRow =
        serde_json::from_value(value).expect("pre-#430 pool row must deserialize with defaults");
    assert_eq!(parsed.score, 0.0);
    assert_eq!(parsed.keyword_boost, 0.0);
    assert_eq!(parsed.selective_match_delta, 0.0);
    assert_eq!(parsed.keyword_reserve_delta, 0.0);
    assert!(!parsed.contributions_complete);
    assert!(parsed.unitemized_lanes.is_empty());
    for mult in [
        parsed.policy_multiplier,
        parsed.agreement_multiplier,
        parsed.graph_multiplier,
        parsed.query_valence_boost,
        parsed.valence_lane_lift,
        parsed.lexical_rescue_lift,
        parsed.pack_trust_multiplier,
        parsed.representation_multiplier,
    ] {
        assert_eq!(mult, 1.0, "a missing multiplier defaults to neutral");
    }
    // The whole report parses the same way, not just one row.
    let mut report = serde_json::to_value(&explain).unwrap();
    for row in report["pool"].as_array_mut().unwrap() {
        let obj = row.as_object_mut().unwrap();
        obj.remove("query_valence_boost");
        obj.remove("contributions_complete");
    }
    let _: crate::types::RecallExplain = serde_json::from_value(report)
        .expect("pre-#430 explain report must deserialize with defaults");
}
