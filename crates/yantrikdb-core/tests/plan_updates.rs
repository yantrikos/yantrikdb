//! Isolated binary so each switch setting gets its own tuning singleton.
use yantrikdb::YantrikDB;

#[test]
fn plan_updates_preserve_the_original_and_only_move_a_matching_decision() {
    if std::env::var_os("YDB_PLAN_TEST_CHILD").is_none() {
        for switch in ["off", "on"] {
            assert!(std::process::Command::new(std::env::current_exe().unwrap())
                .env("YDB_PLAN_TEST_CHILD", switch)
                .env("YANTRIKDB_PLAN_UPDATES", switch)
                .status()
                .unwrap()
                .success());
        }
        return;
    }
    let enabled = std::env::var("YDB_PLAN_TEST_CHILD").unwrap() == "on";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plans.db");
    let db = YantrikDB::new(path.to_str().unwrap(), 8).unwrap();
    let mut q = [0.0f32; 8];
    q[0] = 1.0;
    let add = |text: &str, t: f64, angle: f32, namespace: &str| {
        let mut v = q;
        v[0] = angle.cos();
        v[1] = angle.sin();
        db.record_with_idempotency(
            text,
            "semantic",
            0.5,
            0.,
            604800.,
            &serde_json::json!({}),
            &v,
            namespace,
            0.9,
            "general",
            "user",
            None,
            None,
            Some(1780000000. + t),
        )
        .unwrap()
    };
    let question = "What is the current plan for the team demo?";
    let old = add("The team demo is scheduled for Monday.", 0., 0., "work");
    let new = add("We postponed the team demo to Friday.", 1., 0.5, "work");
    add("The team demo slides were updated.", 2., 0.7, "work");
    let search = |query, history, window, k, ns| {
        db.recall(
            &q,
            k,
            window,
            None,
            false,
            false,
            Some(query),
            true,
            ns,
            None,
            None,
            None,
            None,
            history,
            None,
            None,
        )
        .unwrap()
    };
    let work = Some("work");
    let winner = search(question, false, None, 1, work);
    assert_eq!(winner[0].rid, if enabled { &new } else { &old }.as_str());
    assert_eq!(
        winner[0].why_retrieved.iter().any(|s| s == "plan_update"),
        enabled
    );
    let rows = search(question, false, None, 3, work);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].rid, winner[0].rid);
    assert!(rows.iter().all(|r| r.superseded_by.is_none()));
    assert_eq!(search(question, true, None, 1, work)[0].rid, old);
    assert_eq!(
        search(question, false, Some((0., 1800000000.)), 1, work)[0].rid,
        old
    );
    assert_eq!(
        search(
            "What was the original plan for the team demo?",
            false,
            None,
            1,
            work
        )[0]
        .rid,
        old
    );
    if enabled {
        // A raised score must not train the learner as a normal score.
        let served = db
            .recall(
                &q,
                1,
                None,
                None,
                false,
                false,
                Some(question),
                false,
                work,
                None,
                None,
                None,
                None,
                false,
                None,
                None,
            )
            .unwrap();
        assert_eq!(served[0].rid, new);
        let conn = rusqlite::Connection::open(&path).unwrap();
        let generation: i64 = conn
            .query_row(
                "SELECT weight_generation FROM recall_impressions WHERE rid = ?1",
                [&new],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(generation, -1);
    }
    add("The team demo was not postponed.", 2.5, 0.8, "work");
    assert!(!search(question, false, None, 4, work)
        .iter()
        .any(|r| r.why_retrieved.iter().any(|s| s == "plan_update")));
    add("The team demo is back on.", 3., 0.8, "work");
    assert!(!search(question, false, None, 3, work)
        .iter()
        .any(|r| r.why_retrieved.iter().any(|s| s == "plan_update")));
    add("The team demo was cancelled.", 4., 0.5, "other");
    assert!(!search(question, false, None, 6, None)
        .iter()
        .any(|r| r.why_retrieved.iter().any(|s| s == "plan_update")));
}
