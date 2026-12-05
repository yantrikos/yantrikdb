//! #109 — `recall_with_response` must expose `include_superseded`, like `recall`.
//!
//! The parity gap was reported by yantrikdb-mcp: the history path needs the
//! superseded records *and* the confidence/hints envelope, and before this the
//! only way to get both was to call `recall()` and rebuild the envelope by
//! hand — losing the hints exactly on the path that needs them.
//!
//! The test asserts the plumbing, not the filtering (the filter itself is
//! covered by the `include_superseded` tests next to the builder): both methods
//! must agree on the rid set, with and without the flag.

use yantrikdb::engine::YantrikDB;
use yantrikdb::types::RecallResult;

/// The engine needs *an* embedder for `correct()` and the text lane; the
/// vectors in this test are supplied by hand, so a toy is enough.
struct Toy;
impl yantrikdb::types::Embedder for Toy {
    fn embed(
        &self,
        _t: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(emb(1.0).to_vec())
    }
    fn dim(&self) -> usize {
        8
    }
}

fn emb(x: f32) -> [f32; 8] {
    [x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

fn plain(db: &YantrikDB, include_superseded: bool) -> Vec<RecallResult> {
    db.recall(
        &emb(1.0),
        5,
        None,
        None,
        false,
        false,
        None, // no query text: this test is about the flag, not the lexical lane
        false,
        Some("n"),
        None,
        None,
        None,
        None,
        include_superseded,
        None,
        None,
    )
    .unwrap()
}

fn with_response(db: &YantrikDB, include_superseded: bool) -> Vec<RecallResult> {
    db.recall_with_response(
        &emb(1.0),
        5,
        None,
        None,
        false,
        false,
        None, // no query text: this test is about the flag, not the lexical lane
        false,
        Some("n"),
        None,
        None,
        include_superseded,
    )
    .unwrap()
    .results
}

fn rids(hits: &[RecallResult]) -> Vec<String> {
    let mut v: Vec<String> = hits.iter().map(|h| h.rid.clone()).collect();
    v.sort();
    v
}

#[test]
fn the_response_path_keeps_the_history_view_and_agrees_with_recall() {
    let mut db = YantrikDB::new(":memory:", 8).unwrap();
    db.set_embedder(Box::new(Toy)).unwrap();
    let old = db
        .record(
            "alpha document",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb(1.0),
            "n",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    // A successor record plus a `supersedes` link is the state the main view
    // filters; `correct()` revises in place and leaves the row current.
    let successor = db
        .record(
            "alpha document, revised",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb(1.0),
            "n",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    // Direction: the successor supersedes the old record.
    db.link(
        &successor,
        &yantrikdb::types::RecordLink {
            target_rid: old.clone(),
            link_type: yantrikdb::types::LinkType::Supersedes,
        },
    )
    .unwrap();

    // Main view: the superseded record is hidden on both paths.
    assert_eq!(
        rids(&plain(&db, false)),
        rids(&with_response(&db, false)),
        "without the flag both paths must agree"
    );
    assert!(
        !rids(&plain(&db, false)).contains(&old),
        "fixture check: the corrected record must be hidden from the main view"
    );

    // History view: both paths must re-admit it, and still agree.
    let history_recall = plain(&db, true);
    let history_response = with_response(&db, true);
    assert!(
        rids(&history_recall).contains(&old),
        "recall(include_superseded = true) must show the superseded record"
    );
    assert!(
        rids(&history_response).contains(&old),
        "recall_with_response(include_superseded = true) must show it too — \
         that is the parity #109 asks for"
    );
    assert_eq!(
        rids(&history_recall),
        rids(&history_response),
        "the two paths must return the same set for the same request"
    );
}

#[test]
fn the_seq_path_keeps_the_history_view_and_agrees_with_recall() {
    // Same contract as the response path: `recall_with_seq` is the
    // read-your-writes variant and used to pass a hard `false` as well, so a
    // caller that needs the watermark *and* the history view had no route.
    let mut db = YantrikDB::new(":memory:", 8).unwrap();
    db.set_embedder(Box::new(Toy)).unwrap();
    let old = db
        .record(
            "alpha document",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb(1.0),
            "n",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    let successor = db
        .record(
            "alpha document, revised",
            "semantic",
            0.5,
            0.0,
            604800.0,
            &serde_json::json!({}),
            &emb(1.0),
            "n",
            0.8,
            "general",
            "user",
            None,
        )
        .unwrap();
    db.link(
        &successor,
        &yantrikdb::types::RecordLink {
            target_rid: old.clone(),
            link_type: yantrikdb::types::LinkType::Supersedes,
        },
    )
    .unwrap();

    let seq = |include_superseded: bool| -> Vec<RecallResult> {
        db.recall_with_seq(
            &emb(1.0),
            5,
            None,
            None,
            false,
            false,
            None,
            false,
            Some("n"),
            None,
            None,
            0,
            std::time::Duration::from_secs(5),
            include_superseded,
        )
        .unwrap()
    };

    assert!(
        !rids(&seq(false)).contains(&old),
        "the main view hides the superseded record on the seq path too"
    );
    assert!(
        rids(&seq(true)).contains(&old),
        "recall_with_seq(include_superseded = true) must show it — the same \
         parity #109 asks for on the seq path"
    );
    assert_eq!(
        rids(&seq(true)),
        rids(&plain(&db, true)),
        "the seq path must agree with recall() for the same request"
    );
}
