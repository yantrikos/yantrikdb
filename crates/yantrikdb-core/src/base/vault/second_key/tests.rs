use super::super::tests::serial;
use super::super::{
    get, init_tables, is_protected, is_unlocked, lock, remove_pin, set_passphrase, store, unlock,
    vault_encryption,
};
use super::*;

const KEY: [u8; 32] = [7; 32];

/// A vault with one entry under "one two three", open.
fn vault() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    init_tables(&conn);
    lock();
    set_passphrase(&conn, "one two three").unwrap();
    let enc = vault_encryption(&conn).unwrap();
    store(
        &conn,
        &enc,
        "example.com",
        "me",
        "hunter2",
        None,
        None,
        None,
    )
    .unwrap();
    conn
}

fn password(conn: &Connection) -> String {
    let enc = vault_encryption(conn).unwrap();
    get(conn, &enc, "example.com").unwrap()[0].password.clone()
}

fn second_keys(conn: &Connection) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM vault_security WHERE key GLOB 'dek_wrapped:*'",
        [],
        |r| r.get(0),
    )
    .unwrap()
}

#[test]
fn a_second_key_opens_the_vault_and_the_passphrase_still_does() {
    let _serial = serial();
    let conn = vault();
    wrap_for(&conn, "boot", &KEY).unwrap();
    lock();
    unlock_for(&conn, "boot", &KEY).unwrap();
    assert_eq!(password(&conn), "hunter2");
    lock();
    unlock(&conn, "one two three").unwrap();
    assert_eq!(password(&conn), "hunter2");
}

#[test]
fn another_key_another_label_and_no_key_open_nothing() {
    let _serial = serial();
    let conn = vault();
    wrap_for(&conn, "boot", &KEY).unwrap();
    // A row copied to another label is not that label's key.
    conn.execute(
        "INSERT INTO vault_security SELECT 'dek_wrapped:other', value FROM vault_security WHERE key = 'dek_wrapped:boot'",
        [],
    )
    .unwrap();
    lock();
    for (label, key) in [
        ("boot", [8; 32]),
        ("other", KEY),
        ("none", KEY),
        ("boot", [0; 32]),
    ] {
        assert!(!opens_for(&conn, label, &key).unwrap(), "{label}");
        assert!(unlock_for(&conn, label, &key).is_err(), "{label}");
        assert!(!is_unlocked(), "{label}");
    }
}

#[test]
fn asking_whether_a_key_opens_the_vault_leaves_it_as_it_is() {
    let _serial = serial();
    let conn = vault();
    wrap_for(&conn, "boot", &KEY).unwrap();
    assert!(opens_for(&conn, "boot", &KEY).unwrap() && is_unlocked());
    lock();
    assert!(opens_for(&conn, "boot", &KEY).unwrap());
    assert!(!is_unlocked());
}

#[test]
fn a_changed_and_a_removed_passphrase_take_every_second_key_with_them() {
    let _serial = serial();
    let conn = vault();
    wrap_for(&conn, "boot", &KEY).unwrap();
    wrap_for(&conn, "other", &KEY).unwrap();
    assert_eq!(second_keys(&conn), 2);
    set_passphrase(&conn, "four five six").unwrap();
    assert_eq!(second_keys(&conn), 0);

    wrap_for(&conn, "boot", &KEY).unwrap();
    remove_pin(&conn).unwrap();
    assert_eq!((second_keys(&conn), is_protected(&conn)), (0, false));
}

/// An engine from before second keys changes the passphrase and leaves the row: the key made
/// beside the old passphrase must not open the vault that was closed to it on purpose.
#[test]
fn a_second_key_an_older_engine_left_behind_opens_nothing() {
    let _serial = serial();
    let conn = vault();
    wrap_for(&conn, "boot", &KEY).unwrap();
    let left: String = conn
        .query_row(
            "SELECT value FROM vault_security WHERE key = 'dek_wrapped:boot'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    set_passphrase(&conn, "four five six").unwrap();
    write_row(&conn, "dek_wrapped:boot", &left).unwrap();
    lock();
    assert!(!opens_for(&conn, "boot", &KEY).unwrap());
    assert!(unlock_for(&conn, "boot", &KEY).is_err() && !is_unlocked());
}

#[test]
fn only_an_open_vault_with_a_passphrase_takes_a_second_key() {
    let _serial = serial();
    let conn = vault();
    lock();
    assert!(wrap_for(&conn, "boot", &KEY).is_err(), "locked");
    assert_eq!(second_keys(&conn), 0);

    let plain = Connection::open_in_memory().unwrap();
    init_tables(&plain);
    vault_encryption(&plain).unwrap();
    assert!(wrap_for(&plain, "boot", &KEY).is_err(), "no passphrase");
    assert!(!opens_for(&plain, "boot", &KEY).unwrap());
    for label in ["", "Boot", "a:b", "a b", &"x".repeat(33)] {
        assert!(row(label).is_err(), "{label:?}");
    }
}

/// The shell's vault lane holds a transaction around everything it does.
#[test]
fn it_works_inside_a_transaction_and_a_rolled_back_one_leaves_nothing() {
    let _serial = serial();
    let conn = vault();
    conn.execute_batch("BEGIN IMMEDIATE").unwrap();
    wrap_for(&conn, "boot", &KEY).unwrap();
    conn.execute_batch("ROLLBACK").unwrap();
    assert_eq!(second_keys(&conn), 0);
    conn.execute_batch("BEGIN IMMEDIATE").unwrap();
    wrap_for(&conn, "boot", &KEY).unwrap();
    conn.execute_batch("COMMIT").unwrap();
    assert!(opens_for(&conn, "boot", &KEY).unwrap());
}
