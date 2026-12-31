use std::cell::{Cell, RefCell};

use rusqlite::Connection;

use super::super::tests::serial;
use super::super::{
    init_tables, key_protection, lock, set_passphrase, unlock, vault_encryption, UNLOCKED,
};
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Refused {
    Nothing,
    Lock,
    Page,
}

thread_local! {
    /// What the system of this test refuses.
    static REFUSED: Cell<Refused> = const { Cell::new(Refused::Nothing) };
    /// For every key this test gave up: whether it was overwritten when its place was given back.
    static OVERWRITTEN: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn unless_refused(page: Option<NonNull<Key>>) -> Option<NonNull<Key>> {
    if REFUSED.get() == Refused::Page {
        if let Some(page) = page {
            system::give_back(page);
        }
        return None;
    }
    page
}

pub(super) fn less_what_is_refused(granted: KeyProtection) -> KeyProtection {
    KeyProtection {
        locked_in_memory: granted.locked_in_memory && REFUSED.get() != Refused::Lock,
        ..granted
    }
}

pub(super) fn given_up(key: &Key) {
    OVERWRITTEN.with_borrow_mut(|all| all.push(*key == [0; 32]));
}

fn vault(passphrase: &str) -> (Connection, String) {
    let conn = Connection::open_in_memory().unwrap();
    init_tables(&conn);
    set_passphrase(&conn, passphrase).unwrap();
    let sealed = vault_encryption(&conn)
        .unwrap()
        .encrypt_string("hunter2")
        .unwrap();
    (conn, sealed)
}

fn opens(conn: &Connection, sealed: &str) -> bool {
    vault_encryption(conn).is_ok_and(|enc| enc.decrypt_string(sealed).unwrap() == "hunter2")
}

/// Where each held key is.
fn addresses() -> Vec<usize> {
    let held = UNLOCKED.lock().unwrap();
    held.iter()
        .map(|(_, page)| page.key().as_ptr() as usize)
        .collect()
}

#[test]
fn a_refusal_still_unlocks_and_the_status_says_so() {
    let _serial = serial();
    lock();
    assert_eq!(key_protection(), None, "nothing is held");
    let (a, in_a) = vault("one two three");

    for (refused, left_out_of_core_dumps) in [
        (Refused::Lock, cfg!(target_os = "linux")),
        (Refused::Page, false),
    ] {
        lock();
        REFUSED.set(refused);
        unlock(&a, "one two three").unwrap();
        REFUSED.set(Refused::Nothing);

        assert!(opens(&a, &in_a));
        let status = Some(KeyProtection {
            locked_in_memory: false,
            left_out_of_core_dumps,
        });
        assert_eq!(key_protection(), status);

        // A second key that gets everything does not hide what the first was refused.
        let (_b, _) = vault("four five six");
        assert_eq!(key_protection(), status);
    }

    lock();
    assert_eq!(key_protection(), None);
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[test]
fn a_held_key_is_locked_where_the_system_allows_it() {
    let _serial = serial();
    lock();
    let (_a, _) = vault("one two three");
    assert_eq!(
        key_protection(),
        Some(KeyProtection {
            locked_in_memory: true,
            left_out_of_core_dumps: cfg!(target_os = "linux"),
        }),
        "this test has to be allowed to lock a page (see `ulimit -l`)"
    );
    lock();
}

#[test]
fn two_open_vaults_have_a_page_each_and_their_keys_are_overwritten() {
    let _serial = serial();
    lock();
    let (a, in_a) = vault("one two three");
    let (b, in_b) = vault("four five six");
    let before = addresses();
    assert_eq!(before.len(), 2);
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    assert!(before.iter().all(|address| address % 4096 == 0));
    assert_ne!(before[0], before[1]);
    OVERWRITTEN.take();

    // Replacing A's key leaves B's where it is, and locked.
    set_passphrase(&a, "seven eight nine").unwrap();
    assert_eq!(OVERWRITTEN.take(), [true]);
    assert_eq!(addresses().len(), 2);
    assert_eq!(addresses()[0], before[1]);
    #[cfg(target_os = "linux")]
    assert!(smaps_flags(before[1]).contains(&"lo".to_string()));
    assert!(opens(&a, &in_a) && opens(&b, &in_b));

    lock();
    assert_eq!(OVERWRITTEN.take(), [true, true]);
    assert!(addresses().is_empty());
    assert!(!opens(&a, &in_a) && !opens(&b, &in_b));
}

/// What the kernel itself says, not what we asked it for.
#[cfg(target_os = "linux")]
#[test]
fn the_kernel_shows_the_page_as_locked_and_left_out_of_dumps() {
    let _serial = serial();
    lock();
    let (_a, _) = vault("one two three");
    let flags = smaps_flags(addresses()[0]);
    for flag in ["lo", "dd"] {
        assert!(
            flags.contains(&flag.to_string()),
            "no {flag} in {flags:?} (see `ulimit -l`)"
        );
    }
    lock();
}

/// The `VmFlags` of the mapping that holds `address`: `lo` is locked, `dd` is left out of dumps.
#[cfg(target_os = "linux")]
fn smaps_flags(address: usize) -> Vec<String> {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut inside = false;
    for line in smaps.lines() {
        let range = line.split(' ').next().unwrap().split_once('-');
        let range = range.and_then(|(from, to)| {
            Some((
                usize::from_str_radix(from, 16).ok()?,
                usize::from_str_radix(to, 16).ok()?,
            ))
        });
        if let Some((from, to)) = range {
            inside = (from..to).contains(&address);
        } else if let Some(flags) = line.strip_prefix("VmFlags:").filter(|_| inside) {
            return flags.split_whitespace().map(String::from).collect();
        }
    }
    panic!("no mapping holds {address:#x}");
}
