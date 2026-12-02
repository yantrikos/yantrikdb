//! The rerank stage's timeline rule never lets a mounted pack's row pass
//! one of the host's own rows: a pack row's `created_at` is when the pack's
//! author wrote it, not a point on the user's timeline, so it keeps the
//! slot the reranker gave it while the host rows around it are put newest
//! first.

use yantrikdb::error::YantrikDbError;
use yantrikdb::types::{Embedder, Reranker};
use yantrikdb::{PackEmbedder, PackManifest, YantrikDB};

const DIM: usize = 8;

struct FakeEmbedder;

impl Embedder for FakeEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        let mut v = [0.0f32; DIM];
        for (i, b) in text.bytes().enumerate() {
            v[i % DIM] += (b as f32) / 255.0;
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        Ok(v.iter().map(|x| x / norm).collect())
    }
    fn dim(&self) -> usize {
        DIM
    }
    fn fingerprint(&self) -> Option<String> {
        Some("E0".to_string())
    }
    fn name(&self) -> Option<String> {
        Some("fake-E0".to_string())
    }
}

/// Along axis 3, tilted onto `tilt_axis`: pairwise cosine 0.8, so the
/// near-duplicate guard never fires, and all close to the query (axis 3).
fn near_query(tilt_axis: usize) -> Vec<f32> {
    let mut v = [0.0f32; DIM];
    v[3] = 1.0;
    v[tilt_axis] = 0.5;
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / norm).collect()
}

fn tmpdir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ydb-timeline-pack-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(db: &YantrikDB, text: &str, emb: &[f32], ns: &str, created_at: Option<f64>) -> String {
    let mut attempt = 0;
    loop {
        match db.record_with_idempotency(
            text,
            "semantic",
            0.6,
            0.0,
            604800.0,
            &serde_json::json!({}),
            emb,
            ns,
            0.9,
            "general",
            "user",
            None,
            None,
            created_at,
        ) {
            Ok(rid) => return rid,
            Err(YantrikDbError::Backpressure { retry_after_ms, .. }) if attempt < 2000 => {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(
                    retry_after_ms.clamp(1, 20),
                ));
            }
            Err(e) => panic!("record failed: {e:?}"),
        }
    }
}

fn manifest() -> PackManifest {
    PackManifest {
        name: "physics".into(),
        version: "1.0.0".into(),
        origin: "test/physics".into(),
        description: Some("test pack".into()),
        embedder: PackEmbedder {
            name: Some("fake".into()),
            digest: Some("E0".into()),
            dim: DIM,
        },
        content_digest: None,
        corpus_rows: 0,
        namespace: None,
        publisher_pubkey: None,
        signature: None,
        constitution: vec![],
        coverage: vec!["particle physics".into()],
        recommended_top_k: None,
        recommended_min_similarity: None,
        reembedded_from: None,
    }
}

/// Scores by a marker in the text: `HOST-A` best, then `PACK`, then
/// `HOST-B`, then `HOST-C`. The pack row's score is high enough that it
/// keeps second place after its trust-tier multiplier.
struct ByMarker;

impl Reranker for ByMarker {
    fn score(
        &self,
        _query: &str,
        docs: &[&str],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(docs
            .iter()
            .map(|d| {
                if d.contains("HOST-A") {
                    9.0
                } else if d.contains("PACK") {
                    9.0
                } else if d.contains("HOST-B") {
                    -3.0
                } else {
                    -4.0
                }
            })
            .collect())
    }
}

#[test]
fn a_newer_pack_row_keeps_its_slot_while_host_rows_go_newest_first() {
    let dir = tmpdir();
    let pack_path = dir.join("physics.ydbpack");
    {
        // The pack's row is written now: newer than every host row.
        let mut author = YantrikDB::new(dir.join("author.db").to_str().unwrap(), DIM).unwrap();
        author.set_embedder(Box::new(FakeEmbedder)).unwrap();
        write(
            &author,
            "PACK gluons bind quarks",
            &near_query(4),
            "physics",
            None,
        );
        author.adopt_embedder_identity().unwrap();
        author
            .seal_pack(pack_path.to_str().unwrap(), &manifest(), Some("physics"))
            .unwrap();
    }
    let mut host = YantrikDB::new(dir.join("host.db").to_str().unwrap(), DIM).unwrap();
    host.set_embedder(Box::new(FakeEmbedder)).unwrap();
    host.adopt_embedder_identity().unwrap();
    let day = 86_400.0;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    write(
        &host,
        "HOST-A oldest",
        &near_query(5),
        "default",
        Some(now - 30.0 * day),
    );
    write(
        &host,
        "HOST-B middle",
        &near_query(6),
        "default",
        Some(now - 20.0 * day),
    );
    write(
        &host,
        "HOST-C newest",
        &near_query(7),
        "default",
        Some(now - 10.0 * day),
    );
    host.mount_pack(pack_path.to_str().unwrap()).unwrap();

    let recall = |query: &str| {
        host.recall_reranked(
            &near_query(3),
            4,
            None,
            None,
            false,
            false,
            query,
            true,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
            Some(&ByMarker),
        )
        .unwrap()
    };
    let markers = |rs: &[yantrikdb::types::RecallResult]| -> Vec<String> {
        rs.iter()
            .map(|r| r.text.split_whitespace().next().unwrap().to_string())
            .collect()
    };

    // Without a trigger: the reranker's order, the pack row second.
    let (plain, report) = recall("which fact holds");
    assert!(report.applied);
    assert!(report.timeline.is_none());
    assert_eq!(markers(&plain), ["HOST-A", "PACK", "HOST-B", "HOST-C"]);
    assert!(
        plain[1].pack.is_some(),
        "the PACK row is the mounted pack's"
    );

    // With one: host rows newest first in the host slots; the pack row,
    // though newest of all, stays second.
    let (timed, report) = recall("which fact holds now");
    let t = report.timeline.expect("the trigger fires");
    assert_eq!((t.trigger.as_str(), t.window, t.moved), ("now", 4, 2));
    assert_eq!(markers(&timed), ["HOST-C", "PACK", "HOST-B", "HOST-A"]);
    assert!(timed[1].pack.is_some());
    assert!(timed[1]
        .why_retrieved
        .iter()
        .all(|w| !w.starts_with("timeline:")));
    let _ = std::fs::remove_dir_all(&dir);
}
