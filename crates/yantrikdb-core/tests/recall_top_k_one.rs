//! #126 — `recall(top_k = 1)` must return the best match.
//!
//! The keyword reserve lifts a matching candidate to `cutoff_score + ε` so it
//! is not stranded below the returned page. With one returned slot the cutoff
//! *is* the best score, so that lift evicts the best match instead of
//! displacing a weaker one. Reported against 0.13.4, still true on main before
//! this test: `top_k=1` returned the similarity-0.0 record because it shared
//! one query term.
//!
//! These are engine-level tests on purpose — the defect lives in the
//! interaction of ranking, the lexical lane and the reserve, not in the
//! reserve's arithmetic alone (the unit test next to `apply_keyword_reserve`
//! covers that half).

use yantrikdb::engine::YantrikDB;

fn emb(x: f32) -> [f32; 8] {
    [x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

/// Two records in one namespace: `alpha` is the exact query vector, `beta` is
/// orthogonal in space but shares the word "document" with the query text —
/// which is what makes it a reserve candidate.
fn two_records() -> YantrikDB {
    let db = YantrikDB::new(":memory:", 8).unwrap();
    for (text, vector) in [("alpha document", 1.0f32), ("beta document", -1.0f32)] {
        db.record(
            text,
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb(vector),
            "n",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    }
    db
}

fn recall(db: &YantrikDB, top_k: usize) -> Vec<yantrikdb::types::RecallResult> {
    db.recall(
        &emb(1.0),
        top_k,
        None,
        None,
        false,
        false,
        Some("alpha document"),
        false,
        Some("n"),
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

#[test]
fn top_k_one_returns_the_best_match_not_a_reserved_candidate() {
    let db = two_records();
    let hits = recall(&db, 1);

    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].text, "alpha document",
        "the best match must survive a single-slot query"
    );
    assert!(
        hits[0].scores.similarity > 0.99,
        "and it must be the embedding-identical record, got similarity {}",
        hits[0].scores.similarity
    );
    assert!(
        !hits[0]
            .why_retrieved
            .iter()
            .any(|w| w == "keyword_reserved"),
        "the only returned slot must not be traded for a keyword match: {:?}",
        hits[0].why_retrieved
    );
}

#[test]
fn top_k_two_keeps_the_similarity_order() {
    let db = two_records();
    let hits = recall(&db, 2);

    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].text, "alpha document");
    assert_eq!(hits[1].text, "beta document");
    assert!(
        hits[0].score > hits[1].score,
        "scores must be ordered: {} vs {}",
        hits[0].score,
        hits[1].score
    );
}
