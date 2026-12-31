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
    /// For every page this test took: whether it was still empty once the lock had been asked for.
    static EMPTY_UNTIL_LOCKED: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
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

pub(super) fn less_what_is_refused(page: NonNull<Key>, granted: KeyProtection) -> KeyProtection {
    // SAFETY: the page is `HeldKey::new`'s, and the system hands it out filled with zeros.
    let empty = unsafe { page.read() } == [0; 32];
    EMPTY_UNTIL_LOCKED.with_borrow_mut(|all| all.push(empty));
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

/// Whether this machine lets the tests hold `pages` locked pages at once; prints why not. It asks
/// the system itself, so that a fault in `system::lock` fails the tests instead of skipping them.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn can_lock(pages: usize) -> bool {
    let taken: Vec<_> = (0..pages).map(|_| system::take_page().unwrap()).collect();
    let refused = taken.iter().find_map(|page| {
        // SAFETY: a page from `take_page`; locking does not change its contents.
        let locked = unsafe { libc::mlock(page.as_ptr().cast(), std::mem::size_of::<Key>()) } == 0;
        (!locked).then(std::io::Error::last_os_error)
    });
    taken.into_iter().for_each(system::give_back);
    if let Some(why) = &refused {
        eprintln!("skipping the check of the lock: {pages} page(s) refused, {why} (`ulimit -l`)");
    }
    refused.is_none()
}

/// Windows lets every process lock a few pages.
#[cfg(windows)]
fn can_lock(_pages: usize) -> bool {
    true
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

        // On the heap too, a key is overwritten.
        OVERWRITTEN.take();
        lock();
        assert_eq!(OVERWRITTEN.take(), [true, true]);
        assert_eq!(key_protection(), None);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[test]
fn a_held_key_is_locked_where_the_system_allows_it() {
    let _serial = serial();
    lock();
    let lockable = can_lock(1);
    EMPTY_UNTIL_LOCKED.take();
    let (_a, _) = vault("one two three");
    assert_eq!(EMPTY_UNTIL_LOCKED.take(), [true], "locked, then written");
    if lockable {
        assert_eq!(
            key_protection(),
            Some(KeyProtection {
                locked_in_memory: true,
                left_out_of_core_dumps: cfg!(target_os = "linux"),
            })
        );
    }
    lock();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_forked_child_does_not_call_its_copy_locked() {
    let _serial = serial();
    lock();
    if !can_lock(1) {
        return;
    }
    let (_a, _) = vault("one two three");
    let in_parent = key_protection().unwrap();
    assert!(in_parent.locked_in_memory);

    // Held across the fork, so that no other thread can leave it locked in the child.
    let held = UNLOCKED.lock().unwrap();
    // SAFETY: the child allocates nothing, cannot panic, and ends in `_exit`.
    let child = unsafe { libc::fork() };
    if child == 0 {
        drop(held);
        let as_it_should = key_protection().is_some_and(|in_child| {
            !in_child.locked_in_memory
                && in_child.left_out_of_core_dumps == in_parent.left_out_of_core_dumps
        });
        // SAFETY: ends the child here, without running anything of the test harness.
        unsafe { libc::_exit(if as_it_should { 0 } else { 1 }) };
    }
    drop(held);
    assert!(child > 0, "{}", std::io::Error::last_os_error());

    let mut status = -1;
    // SAFETY: waits for the child above and writes only `status`.
    assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
    assert_eq!(status, 0, "the child's answer was wrong");
    assert_eq!(key_protection(), Some(in_parent));
    lock();
}

#[test]
fn two_open_vaults_have_a_page_each_and_their_keys_are_overwritten() {
    let _serial = serial();
    lock();
    #[cfg(target_os = "linux")]
    let lockable = can_lock(2);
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
    if lockable {
        assert!(smaps_flags(before[1]).unwrap().contains(&"lo".into()));
    }
    assert!(opens(&a, &in_a) && opens(&b, &in_b));

    lock();
    assert_eq!(OVERWRITTEN.take(), [true, true]);
    assert!(addresses().is_empty());
    assert!(!opens(&a, &in_a) && !opens(&b, &in_b));
}

/// What the kernel itself says, not what we asked it for.
#[cfg(target_os = "linux")]
#[test]
fn the_kernel_shows_the_page_as_locked_and_left_out_of_dumps_until_it_is_given_back() {
    let _serial = serial();
    lock();
    let lockable = can_lock(1);
    let (_a, _) = vault("one two three");
    let page = addresses()[0];
    let flags = smaps_flags(page).unwrap();
    assert!(flags.contains(&"dd".into()), "no dd in {flags:?}");
    if lockable {
        assert!(flags.contains(&"lo".into()), "no lo in {flags:?}");
    }

    // Another thread may be given the same address at once, but not a page left out of dumps.
    lock();
    let after = smaps_flags(page).unwrap_or_default();
    assert!(!after.contains(&"dd".into()), "never unmapped: {after:?}");
}

/// The `VmFlags` of the mapping that holds `address`, if there is one: `lo` is locked, `dd` is left
/// out of dumps.
#[cfg(target_os = "linux")]
fn smaps_flags(address: usize) -> Option<Vec<String>> {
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
            return Some(flags.split_whitespace().map(String::from).collect());
        }
    }
    None
}
