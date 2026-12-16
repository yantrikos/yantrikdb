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
            "valence_multiplier",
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
            row["valence_multiplier"].as_f64().unwrap(),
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
