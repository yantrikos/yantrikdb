//! Secure credential vault baked into YantrikDB.
//!
//! Credentials are encrypted with AES-256-GCM under a vault-specific data key. Only the service
//! name and metadata are stored in the clear, for listing and search.
//!
//! # What the key is protected by, and what it used to be
//!
//! The data key was previously written to the `vault_security` table as plain base64 — in the
//! same SQLite file as the ciphertext it decrypts. That is not encryption at rest; it is
//! obfuscation with an extra step. Anyone holding the file held every credential: a stolen
//! laptop, a copied VM disk, a backup, a snapshot.
//!
//! The PIN did not help. It was an unsalted single-round BLAKE3 hash, stored in the same table,
//! and it never derived anything — `verify_pin` returned `true` when no PIN was set, so
//! `DELETE FROM vault_security WHERE key='pin_hash'` was the whole bypass, with no cryptography
//! involved at any point.
//!
//! Now the data key is *wrapped*: encrypted under a key-encryption key derived from the user's
//! passphrase with Argon2id, and only the wrapped form is stored. The file alone is no longer
//! enough. A wrong passphrase produces a KEK that fails AEAD authentication rather than
//! plausible-looking garbage, so there is nothing to brute-force offline except Argon2id itself.
//!
//! [`unlock`] holds the unwrapped key in memory for the life of the process and nowhere else.
//! [`lock`] overwrites it.
//!
//! # What holding the key in memory leaves open
//!
//! Each held key has a memory page of its own where the system gives one, and the system is asked
//! to keep it out of swap (Linux, macOS, Windows) and out of core dumps (Linux only). An unlock
//! never fails over it: [`key_protection`] says what was granted. This reduces where the key can
//! end up. It does not cover:
//!
//! - the copies made in ordinary memory while the key is unwrapped or a cipher is in use. They are
//!   short-lived, but most are not overwritten, so their bytes can stay until the memory is used
//!   again. Nor does [`lock`] reach an [`EncryptionProvider`] that a caller keeps;
//! - anything that can read this process's memory, such as a debugger or the administrator;
//! - hibernation, which writes all of memory to disk, locked or not;
//! - a child made by `fork`: it gets a copy of the key, and memory locks are not inherited.
//!
//! # Vaults created before this
//!
//! They still open, because refusing would lock people out of their own credentials. But
//! [`is_protected`] reports false for them and [`set_passphrase`] migrates them in place: it
//! wraps the existing key and deletes the plaintext row, so the entries survive and the exposure
//! does not.

mod key_page;
mod second_key;

pub use second_key::{opens_for, unlock_for, wrap_for};

use std::sync::Mutex;

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use rand::Rng;
use rusqlite::{Connection, OptionalExtension};

use super::encryption::{self, EncryptionProvider};
use super::error::{Result, YantrikDbError};
use crate::engine::savepoint::SavepointGuard;
use key_page::HeldKey;

/// The unwrapped data keys this process holds, one per vault a passphrase has opened.
///
/// In memory, never on disk. A caller that has not unlocked gets an error rather than data,
/// which is the point of wrapping the key in the first place.
///
/// Keyed by the vault's `kdf_salt` (16 random bytes, written with the wrapped key), so a key is
/// only ever used for the vault it was unwrapped from. It used to be one slot for the whole
/// process, and every vault in the process used whatever key sat in it: with one vault unlocked,
/// a second vault could not be read, and protecting the second wrapped the FIRST vault's key,
/// deleted its own and left its entries undecryptable for good.
static UNLOCKED: Mutex<Vec<(String, HeldKey)>> = Mutex::new(Vec::new());

/// The key this process holds for this vault, if it has been unlocked.
fn held_key(conn: &Connection) -> Result<Option<[u8; 32]>> {
    let Some(salt) = read_row(conn, "kdf_salt")? else {
        return Ok(None);
    };
    let Ok(guard) = UNLOCKED.lock() else {
        return Ok(None);
    };
    Ok(guard
        .iter()
        .find(|(s, _)| *s == salt)
        .map(|(_, page)| *page.key()))
}

/// Hold `dek` as the key of the vault whose salt is `salt`.
fn hold_key(salt: String, dek: [u8; 32]) {
    if let Ok(mut guard) = UNLOCKED.lock() {
        forget_in(&mut guard, &salt);
        guard.push((salt, HeldKey::new(&dek)));
    }
}

/// Forget the key held for one salt, overwriting it first (see [`lock`]).
fn forget_key(salt: &str) {
    if let Ok(mut guard) = UNLOCKED.lock() {
        forget_in(&mut guard, salt);
    }
}

/// Dropping a [`HeldKey`] overwrites its key.
fn forget_in(held: &mut Vec<(String, HeldKey)>, salt: &str) {
    held.retain(|(s, _)| s != salt);
}

/// How hard it is to turn a passphrase into a key.
///
/// The defaults from the Argon2 RFC's second recommended configuration: 19 MiB, 2 passes. Chosen
/// for the threat that matters here — someone with the file, guessing offline — where the cost per
/// guess is the only thing standing between a six-character passphrase and every credential.
/// A single unlock costs a fraction of a second; a billion guesses cost a very long time.
const KDF_MEMORY_KIB: u32 = 19 * 1024;
const KDF_PASSES: u32 = 2;
const KDF_LANES: u32 = 1;

/// Derive the key-encryption key from a passphrase and the vault's salt.
fn derive_kek(passphrase: &str, salt: &[u8]) -> Result<[u8; 32]> {
    use argon2::{Algorithm, Argon2, Params, Version};

    let params = Params::new(KDF_MEMORY_KIB, KDF_PASSES, KDF_LANES, Some(32))
        .map_err(|e| YantrikDbError::Encryption(format!("argon2 params: {e}")))?;
    let argon = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);

    let mut kek = [0u8; 32];
    argon
        .hash_password_into(passphrase.as_bytes(), salt, &mut kek)
        .map_err(|e| YantrikDbError::Encryption(format!("argon2: {e}")))?;
    Ok(kek)
}

/// One value of the security table. `Ok(None)` means the row is not there, and nothing else does:
/// a read that failed (a busy file, an I/O error, a value of another type) is an error. Taking a
/// failed read for a missing key is how a vault's only key came to be replaced by a new one.
fn read_row(conn: &Connection, key: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT value FROM vault_security WHERE key = ?1",
            rusqlite::params![key],
            |row| row.get(0),
        )
        .optional()?)
}

fn write_row(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO vault_security (key, value) VALUES (?1, ?2)",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// Run `f` so that all of its writes land or none do.
///
/// The salt, the wrapped key and the plaintext key only make sense together: a new salt beside
/// the old wrapped key is a vault no passphrase opens. A savepoint rather than a transaction, so
/// it also works for a caller that already has one open.
fn atomically<T>(conn: &Connection, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let guard = SavepointGuard::new(conn, "vault_key")?;
    let value = f()?;
    guard.release()?;
    Ok(value)
}

/// Whether this vault's key is wrapped under a passphrase, or why that could not be read.
fn protected(conn: &Connection) -> Result<bool> {
    Ok(read_row(conn, "dek_wrapped")?.is_some())
}

/// Whether this vault's key is wrapped under a passphrase.
///
/// False means the key is still sitting in the file next to the ciphertext, which is the state
/// every vault created before this was in. Reported rather than assumed, so a caller can tell the
/// user the truth about their own vault.
///
/// If the answer cannot be read, this says true, so a caller asks for the passphrase instead of
/// skipping it. A database with no vault tables yet is not protected.
pub fn is_protected(conn: &Connection) -> bool {
    protected(conn).unwrap_or_else(|_| {
        conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'vault_security'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map_or(true, |tables| tables > 0)
    })
}

/// Whether this process currently holds an unwrapped key, for any vault.
/// [`vault_encryption`] still refuses a vault whose own key it does not hold.
pub fn is_unlocked() -> bool {
    UNLOCKED.lock().map(|g| !g.is_empty()).unwrap_or(false)
}

/// What the system granted for the keys held in memory: see [`key_protection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct KeyProtection {
    /// Kept out of swap. Not out of a hibernation image.
    pub locked_in_memory: bool,
    /// Kept out of core dumps. Done on Linux only; false everywhere else.
    pub left_out_of_core_dumps: bool,
}

/// How the keys this process holds are protected in memory, or `None` when it holds none.
///
/// Each answer is true only if it is true of every held key. A vault opens and works the same
/// either way; the module's text says what neither covers.
///
/// A child made by `fork` has a copy of each key without its lock, and `locked_in_memory` is false
/// there. A host that calls `munlockall()` also ends the locks, and that is not noticed here:
/// `locked_in_memory` stays true.
pub fn key_protection() -> Option<KeyProtection> {
    let guard = UNLOCKED.lock().ok()?;
    guard
        .iter()
        .map(|(_, page)| page.protection())
        .reduce(|all, one| KeyProtection {
            locked_in_memory: all.locked_in_memory && one.locked_in_memory,
            left_out_of_core_dumps: all.left_out_of_core_dumps && one.left_out_of_core_dumps,
        })
}

/// Open the vault with a passphrase, and keep the key for this process.
///
/// A wrong passphrase fails here, at AEAD authentication, rather than producing a key that
/// silently decrypts to nonsense.
pub fn unlock(conn: &Connection, passphrase: &str) -> Result<EncryptionProvider> {
    let salt_b64 = read_row(conn, "kdf_salt")?.ok_or_else(|| {
        YantrikDbError::Encryption(
            "this vault has no passphrase; call set_passphrase to protect it".into(),
        )
    })?;
    let wrapped_b64 = read_row(conn, "dek_wrapped")?
        .ok_or_else(|| YantrikDbError::Encryption("this vault has no wrapped key".into()))?;

    let salt = B64
        .decode(&salt_b64)
        .map_err(|e| YantrikDbError::Encryption(format!("salt decode: {e}")))?;
    let wrapped = B64
        .decode(&wrapped_b64)
        .map_err(|e| YantrikDbError::Encryption(format!("wrapped key decode: {e}")))?;

    let kek = derive_kek(passphrase, &salt)?;
    let dek = encryption::unwrap_dek(&kek, &wrapped)
        .map_err(|_| YantrikDbError::Encryption("wrong passphrase".into()))?;

    hold_key(salt_b64, dek);
    Ok(EncryptionProvider::from_dek(&dek))
}

/// Forget every key this process holds. No vault can be read again without its passphrase.
pub fn lock() {
    if let Ok(mut guard) = UNLOCKED.lock() {
        // Each key is overwritten before its page is freed (see `HeldKey`): a freed buffer keeps
        // its contents until something else claims it.
        guard.clear();
    }
}

/// Protect this vault with a passphrase, migrating an unprotected one in place.
///
/// Existing entries are preserved: the data key they were encrypted under is kept and wrapped,
/// rather than replaced. What goes away is the copy of it stored in the clear.
pub fn set_passphrase(conn: &Connection, passphrase: &str) -> Result<()> {
    if passphrase.trim().is_empty() {
        return Err(YantrikDbError::Encryption(
            "a passphrase cannot be empty".into(),
        ));
    }

    // Read and written as one step: see `atomically`. The keys held in memory change only once
    // the file has.
    let (old_salt, salt_b64, dek) = atomically(conn, || {
        // The key to keep: whatever is currently in use, so nothing already stored becomes
        // unreadable. A protected vault that is locked has no key to keep; generating a fresh one
        // here would silently orphan every entry, so it is refused instead. So is a key that is
        // there but cannot be read.
        let old_salt = read_row(conn, "kdf_salt")?;
        let dek = if let Some(existing) = current_dek(conn)? {
            existing
        } else if protected(conn)? {
            return Err(YantrikDbError::Encryption(
                "the vault is locked; unlock it before changing its passphrase".into(),
            ));
        } else {
            encryption::generate_key()
        };

        let mut salt = [0u8; 16];
        rand::thread_rng().fill(&mut salt);
        let kek = derive_kek(passphrase, &salt)?;
        let wrapped = encryption::wrap_dek(&kek, &dek)?;
        let salt_b64 = B64.encode(salt);

        write_row(conn, "kdf_salt", &salt_b64)?;
        write_row(conn, "dek_wrapped", &B64.encode(&wrapped))?;
        write_row(conn, "kdf", "argon2id")?;
        second_key::forget_all(conn)?;

        // The whole point. Until this row is gone the file still contains the key.
        conn.execute("DELETE FROM vault_security WHERE key = 'vault_dek'", [])?;
        // And the old PIN hash, which protected nothing and would only mislead anyone reading
        // the table about what is guarding this vault.
        conn.execute("DELETE FROM vault_security WHERE key = 'pin_hash'", [])?;
        Ok((old_salt, salt_b64, dek))
    })?;

    if let Some(old) = old_salt {
        forget_key(&old);
    }
    hold_key(salt_b64, dek);
    Ok(())
}

/// This vault's data key: the one held for it in memory, or its legacy plaintext row.
/// Never another vault's. `Ok(None)` only when there is no such row; a key that is there but
/// cannot be read or decoded is an error, so no caller replaces it.
fn current_dek(conn: &Connection) -> Result<Option<[u8; 32]>> {
    if let Some(dek) = held_key(conn)? {
        return Ok(Some(dek));
    }
    read_plain_dek(conn)
}

/// The data key stored in the clear, if this vault has one.
fn read_plain_dek(conn: &Connection) -> Result<Option<[u8; 32]>> {
    let Some(b64) = read_row(conn, "vault_dek")? else {
        return Ok(None);
    };
    let bytes = B64
        .decode(&b64)
        .map_err(|e| YantrikDbError::Encryption(format!("vault DEK decode: {e}")))?;
    let dek = <[u8; 32]>::try_from(bytes.as_slice()).map_err(|_| {
        YantrikDbError::Encryption(format!("vault DEK wrong length: {}", bytes.len()))
    })?;
    Ok(Some(dek))
}

/// Give a vault with no key its first one, and return the key the file ends up with.
///
/// Never replaces a key. The check and the write are one statement, so if another connection
/// stored a key first, theirs is used, and if it set a passphrase first, nothing is written.
fn create_plain_dek(conn: &Connection) -> Result<[u8; 32]> {
    conn.execute(
        "INSERT INTO vault_security (key, value) SELECT 'vault_dek', ?1 \
         WHERE NOT EXISTS (SELECT 1 FROM vault_security WHERE key IN ('vault_dek', 'dek_wrapped'))",
        rusqlite::params![B64.encode(encryption::generate_key())],
    )?;
    read_plain_dek(conn)?.ok_or_else(locked)
}

fn locked() -> YantrikDbError {
    YantrikDbError::Encryption("the vault is locked; unlock it with its passphrase".into())
}

/// Get or create the vault's own EncryptionProvider.
///
/// The vault DEK is stored in the `vault_security` table, auto-generated on first access.
/// This is independent of the DB-level encryption — works even when the DB is opened
/// without a master key.
///
/// A key is generated only for a vault that has none. If the stored key cannot be read, this
/// fails and leaves it alone.
pub fn vault_encryption(conn: &Connection) -> Result<EncryptionProvider> {
    // Unlocked in this process: use the key we already hold for THIS vault.
    if let Some(dek) = held_key(conn)? {
        return Ok(EncryptionProvider::from_dek(&dek));
    }

    // Protected but not unlocked. Refused, and told why — this is the case the wrapping exists
    // for, and quietly falling back to anything else would undo it.
    if protected(conn)? {
        return Err(locked());
    }

    let dek = match read_plain_dek(conn)? {
        Some(dek) => dek,
        None => create_plain_dek(conn)?,
    };
    Ok(EncryptionProvider::from_dek(&dek))
}

/// Initialize vault tables. Called during DB setup.
pub fn init_tables(conn: &Connection) {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS vault_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            service TEXT NOT NULL,
            username_enc TEXT NOT NULL,
            password_enc TEXT NOT NULL,
            url TEXT,
            notes_enc TEXT,
            category TEXT NOT NULL DEFAULT 'general',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE(service, url)
        );
        CREATE INDEX IF NOT EXISTS idx_vault_service ON vault_entries(service);
        CREATE INDEX IF NOT EXISTS idx_vault_category ON vault_entries(category);
        CREATE TABLE IF NOT EXISTS vault_security (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );",
    )
    .expect("vault schema creation");
}

/// A decrypted vault entry.
#[derive(Debug, Clone)]
pub struct VaultEntry {
    pub id: i64,
    pub service: String,
    pub username: String,
    pub password: String,
    pub url: Option<String>,
    pub notes: Option<String>,
    pub category: String,
    pub created_at: f64,
    pub updated_at: f64,
}

/// A vault entry without sensitive fields (for listing).
#[derive(Debug, Clone)]
pub struct VaultListEntry {
    pub id: i64,
    pub service: String,
    pub url: Option<String>,
    pub category: String,
    pub updated_at: f64,
}

/// Store a credential in the vault.
pub fn store(
    conn: &Connection,
    enc: &EncryptionProvider,
    service: &str,
    username: &str,
    password: &str,
    url: Option<&str>,
    notes: Option<&str>,
    category: Option<&str>,
) -> Result<i64> {
    let now = crate::time::now_secs();

    let username_enc = enc.encrypt_string(username)?;
    let password_enc = enc.encrypt_string(password)?;
    let notes_enc = notes.map(|n| enc.encrypt_string(n)).transpose()?;
    let cat = category.unwrap_or("general");

    // Try UPDATE first for upsert — ON CONFLICT doesn't match NULLs in url
    let updated = conn.execute(
        "UPDATE vault_entries SET username_enc = ?1, password_enc = ?2, \
         notes_enc = ?3, category = ?4, updated_at = ?5 \
         WHERE service = ?6 AND (url IS ?7)",
        rusqlite::params![
            username_enc,
            password_enc,
            notes_enc,
            cat,
            now,
            service,
            url
        ],
    )?;
    if updated == 0 {
        conn.execute(
            "INSERT INTO vault_entries \
             (service, username_enc, password_enc, url, notes_enc, category, created_at, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
            rusqlite::params![service, username_enc, password_enc, url, notes_enc, cat, now],
        )?;
    }

    let id = conn.last_insert_rowid();
    Ok(id)
}

/// Retrieve a credential by service name (decrypted).
pub fn get(conn: &Connection, enc: &EncryptionProvider, service: &str) -> Result<Vec<VaultEntry>> {
    let mut stmt = conn.prepare(
        "SELECT id, service, username_enc, password_enc, url, notes_enc, category, created_at, updated_at
         FROM vault_entries WHERE service = ?1 ORDER BY updated_at DESC"
    )?;

    let rows = stmt.query_map(rusqlite::params![service], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, Option<String>>(4)?,
            row.get::<_, Option<String>>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, f64>(7)?,
            row.get::<_, f64>(8)?,
        ))
    })?;

    let mut entries = Vec::new();
    for row in rows {
        let (id, svc, u_enc, p_enc, url, n_enc, cat, created, updated) = row?;

        let username = enc.decrypt_string(&u_enc)?;
        let password = enc.decrypt_string(&p_enc)?;
        let notes = n_enc.map(|n| enc.decrypt_string(&n)).transpose()?;

        entries.push(VaultEntry {
            id,
            service: svc,
            username,
            password,
            url,
            notes,
            category: cat,
            created_at: created,
            updated_at: updated,
        });
    }
    Ok(entries)
}

/// Search vault entries by service name pattern (case-insensitive).
pub fn search(conn: &Connection, enc: &EncryptionProvider, query: &str) -> Result<Vec<VaultEntry>> {
    let pattern = format!("%{query}%");
    let mut stmt = conn.prepare(
        "SELECT id, service, username_enc, password_enc, url, notes_enc, category, created_at, updated_at
         FROM vault_entries WHERE service LIKE ?1 ORDER BY updated_at DESC LIMIT 20"
    )?;

    let rows = stmt.query_map(rusqlite::params![pattern], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, Option<String>>(4)?,
            row.get::<_, Option<String>>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, f64>(7)?,
            row.get::<_, f64>(8)?,
        ))
    })?;

    let mut entries = Vec::new();
    for row in rows {
        let (id, svc, u_enc, p_enc, url, n_enc, cat, created, updated) = row?;

        let username = enc.decrypt_string(&u_enc)?;
        let password = enc.decrypt_string(&p_enc)?;
        let notes = n_enc.map(|n| enc.decrypt_string(&n)).transpose()?;

        entries.push(VaultEntry {
            id,
            service: svc,
            username,
            password,
            url,
            notes,
            category: cat,
            created_at: created,
            updated_at: updated,
        });
    }
    Ok(entries)
}

/// List all vault entries (without decrypted sensitive fields).
pub fn list(conn: &Connection) -> Result<Vec<VaultListEntry>> {
    let mut stmt = conn.prepare(
        "SELECT id, service, url, category, updated_at
         FROM vault_entries ORDER BY service ASC",
    )?;

    let rows = stmt.query_map([], |row| {
        Ok(VaultListEntry {
            id: row.get(0)?,
            service: row.get(1)?,
            url: row.get(2)?,
            category: row.get(3)?,
            updated_at: row.get(4)?,
        })
    })?;

    rows.into_iter().map(|r| Ok(r?)).collect()
}

/// Delete a vault entry by ID.
pub fn delete(conn: &Connection, id: i64) -> Result<bool> {
    let changed = conn.execute(
        "DELETE FROM vault_entries WHERE id = ?1",
        rusqlite::params![id],
    )?;
    Ok(changed > 0)
}

/// Delete a vault entry by service name.
pub fn delete_by_service(conn: &Connection, service: &str) -> Result<usize> {
    let changed = conn.execute(
        "DELETE FROM vault_entries WHERE service = ?1",
        rusqlite::params![service],
    )?;
    Ok(changed)
}

// ── Security PIN ──

/// Set or update the vault security PIN. Stores a blake3 hash.
/// Set the vault's PIN, which is now the passphrase that protects it.
///
/// One concept rather than two. It used to be a separate thing: a hash in a table that gated the
/// tools while the actual key sat beside it in the clear, so the PIN could be deleted and the
/// vault read anyway. Now the PIN *is* what the key is wrapped under, and there is nothing to
/// delete that would help.
///
/// A vault that already has entries keeps them: see [`set_passphrase`].
pub fn set_pin(conn: &Connection, pin: &str) -> Result<()> {
    set_passphrase(conn, pin)
}

/// Check a PIN by using it: it either unwraps the vault's key or it does not.
///
/// This is the difference between the old version and this one. Before, it compared a hash and
/// the answer had no bearing on whether the data could be read — the key was readable either way.
/// Now a correct PIN is the only thing that produces a usable key, and a wrong one fails AEAD
/// authentication rather than returning a plausible-looking wrong answer.
///
/// A side effect worth knowing about: success leaves the vault unlocked for this process, so a
/// caller that verifies and then reads does not have to pass the PIN twice.
///
/// Still returns true for a vault with no passphrase, because there is nothing to check and
/// refusing would lock people out of vaults created before this existed. [`is_protected`] is how
/// a caller tells the two apart.
pub fn verify_pin(conn: &Connection, pin: &str) -> bool {
    if !is_protected(conn) {
        return true;
    }
    unlock(conn, pin).is_ok()
}

/// Whether this vault is protected by a PIN.
///
/// Now the same question as [`is_protected`]: a PIN that does not wrap the key is not protection,
/// so there is only one thing left to report.
pub fn has_pin(conn: &Connection) -> bool {
    is_protected(conn)
}

/// Remove the vault's protection, putting its key back in the file in the clear.
///
/// It has to be said plainly rather than done quietly: with no passphrase there is nothing to
/// wrap the key under, so removing the PIN means writing the key next to the data it decrypts.
/// Anyone who can read the file can then read every credential. That is what this used to be all
/// the time; now it is a choice someone makes.
///
/// Requires the vault to be unlocked, because the key has to come from somewhere.
pub fn remove_pin(conn: &Connection) -> Result<()> {
    if !protected(conn)? {
        // Nothing to remove. The legacy `pin_hash` row, if one survives, protects nothing.
        conn.execute("DELETE FROM vault_security WHERE key = 'pin_hash'", [])?;
        return Ok(());
    }

    let salt = atomically(conn, || {
        let dek = current_dek(conn)?.ok_or_else(|| {
            YantrikDbError::Encryption("unlock the vault before removing its protection".into())
        })?;
        let salt = read_row(conn, "kdf_salt")?;

        write_row(conn, "vault_dek", &B64.encode(dek))?;
        conn.execute("DELETE FROM vault_security WHERE key = 'dek_wrapped'", [])?;
        conn.execute("DELETE FROM vault_security WHERE key = 'kdf_salt'", [])?;
        conn.execute("DELETE FROM vault_security WHERE key = 'kdf'", [])?;
        second_key::forget_all(conn)?;
        Ok(salt)
    })?;
    if let Some(salt) = salt {
        forget_key(&salt);
    }
    Ok(())
}

/// Generate a cryptographically secure random password.
pub fn generate_password(length: usize, include_special: bool) -> String {
    let length = length.clamp(8, 128);
    let mut rng = rand::thread_rng();

    let lowercase = b"abcdefghijkmnopqrstuvwxyz"; // no l (ambiguous)
    let uppercase = b"ABCDEFGHJKLMNPQRSTUVWXYZ"; // no I, O (ambiguous)
    let digits = b"23456789"; // no 0, 1 (ambiguous)
    let special = b"!@#$%^&*-_=+?";

    let mut charset: Vec<u8> = Vec::new();
    charset.extend_from_slice(lowercase);
    charset.extend_from_slice(uppercase);
    charset.extend_from_slice(digits);
    if include_special {
        charset.extend_from_slice(special);
    }

    // Ensure at least one of each category
    let mut password: Vec<u8> = Vec::with_capacity(length);
    password.push(lowercase[rng.gen_range(0..lowercase.len())]);
    password.push(uppercase[rng.gen_range(0..uppercase.len())]);
    password.push(digits[rng.gen_range(0..digits.len())]);
    if include_special {
        password.push(special[rng.gen_range(0..special.len())]);
    }

    while password.len() < length {
        password.push(charset[rng.gen_range(0..charset.len())]);
    }

    // Shuffle (Fisher-Yates)
    for i in (1..password.len()).rev() {
        let j = rng.gen_range(0..=i);
        password.swap(i, j);
    }

    String::from_utf8(password).expect("ASCII password")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encryption::{generate_key, EncryptionProvider};

    fn setup() -> (Connection, EncryptionProvider) {
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        let dek = generate_key();
        let enc = EncryptionProvider::from_dek(&dek);
        (conn, enc)
    }

    /// The unwrapped keys live in one process-wide table and `lock()` clears all of it, so tests
    /// that touch it run one at a time; in parallel, one test's `lock()` emptied another's vault
    /// between its `set_passphrase` and its read (seen on Windows CI).
    pub(super) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // ── What the wrapping is for ────────────────────────────────────
    //
    // These tests are written as attacks, because that is the only way to know whether a
    // protection protects anything. Each one is a thing that used to work.

    /// The bypass, exactly as it was: the PIN was a row in a table, and deleting the row was the
    /// whole of it. `verify_pin` returned true when no PIN was set, and no cryptography was
    /// involved at any point.
    #[test]
    fn deleting_the_pin_row_no_longer_opens_the_vault() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        set_passphrase(&conn, "correct horse battery staple").unwrap();
        let enc = vault_encryption(&conn).unwrap();
        store(
            &conn,
            &enc,
            "reddit.com",
            "someone",
            "hunter2",
            None,
            None,
            None,
        )
        .unwrap();

        // An attacker with the file does the thing that used to work.
        conn.execute("DELETE FROM vault_security WHERE key = 'pin_hash'", [])
            .unwrap();
        lock(); // and comes to it fresh, as a new process would

        let denied = vault_encryption(&conn);
        assert!(
            denied.is_err(),
            "deleting a row must not open a wrapped vault"
        );
    }

    /// The file used to be enough on its own. It must not be.
    #[test]
    fn the_database_file_alone_does_not_contain_the_key() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        set_passphrase(&conn, "a passphrase").unwrap();

        // The row the key used to live in is gone, and nothing else holds it in the clear.
        let plaintext_key: Option<String> = conn
            .query_row(
                "SELECT value FROM vault_security WHERE key = 'vault_dek'",
                [],
                |r| r.get(0),
            )
            .ok();
        assert!(
            plaintext_key.is_none(),
            "the unwrapped key must not be in the file"
        );

        // And what is left cannot be turned back into it without the passphrase.
        lock();
        assert!(vault_encryption(&conn).is_err());
    }

    /// The property, stated directly: nothing left in the file is the key.
    ///
    /// The previous test checks that one named row is gone. This one checks the thing that row
    /// being gone was supposed to achieve — that no value anywhere in the security table can be
    /// used as a key to read an entry. It is the test that would have failed loudest before, and
    /// the one that would catch a future change putting the key back by another name.
    #[test]
    fn no_value_left_in_the_file_can_decrypt_an_entry() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        set_passphrase(&conn, "a real passphrase").unwrap();
        let enc = vault_encryption(&conn).unwrap();
        store(
            &conn,
            &enc,
            "bank.example",
            "me",
            "the-secret",
            None,
            None,
            None,
        )
        .unwrap();
        lock();

        let mut stmt = conn.prepare("SELECT value FROM vault_security").unwrap();
        let values: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .filter_map(|v| v.ok())
            .collect();
        assert!(
            !values.is_empty(),
            "the table should still hold the salt and the wrapped key"
        );

        for value in &values {
            let Ok(bytes) = B64.decode(value) else {
                continue;
            };
            if bytes.len() != 32 {
                continue;
            }
            let mut candidate = [0u8; 32];
            candidate.copy_from_slice(&bytes);
            let guess = EncryptionProvider::from_dek(&candidate);
            assert!(
                get(&conn, &guess, "bank.example").is_err()
                    || get(&conn, &guess, "bank.example").unwrap().is_empty(),
                "a value stored in the file decrypted a credential"
            );
        }
    }

    #[test]
    fn a_wrong_passphrase_fails_rather_than_producing_nonsense() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        set_passphrase(&conn, "the right one").unwrap();
        lock();

        let wrong = unlock(&conn, "the wrong one");
        assert!(wrong.is_err(), "a wrong passphrase must not unwrap the key");
        // It fails at authentication, so there is no plausible-looking output to sift through.
        assert!(format!("{:?}", wrong.err().unwrap()).contains("passphrase"));

        assert!(unlock(&conn, "the right one").is_ok());
    }

    /// Migration must not cost anyone their credentials, or nobody will run it.
    #[test]
    fn protecting_an_existing_vault_keeps_what_is_in_it() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        // A vault as they exist today: key in the clear, entry stored under it.
        let enc = vault_encryption(&conn).unwrap();
        store(&conn, &enc, "x.com", "me", "s3cret", None, None, None).unwrap();
        assert!(!is_protected(&conn));

        set_passphrase(&conn, "now protected").unwrap();
        assert!(is_protected(&conn));

        lock();
        let enc = unlock(&conn, "now protected").unwrap();
        let entries = get(&conn, &enc, "x.com").unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].password, "s3cret",
            "the entry must survive being protected"
        );
    }

    #[test]
    fn locking_forgets_the_key() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        set_passphrase(&conn, "open sesame").unwrap();
        assert!(is_unlocked());
        assert!(vault_encryption(&conn).is_ok());

        lock();
        assert!(!is_unlocked());
        assert!(
            vault_encryption(&conn).is_err(),
            "a locked vault must stay shut"
        );
    }

    /// A vault made before any of this still opens, because refusing would lock people out of
    /// their own credentials — but it must not claim to be protected.
    #[test]
    fn a_legacy_vault_still_opens_and_says_it_is_unprotected() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();

        let enc = vault_encryption(&conn).unwrap();
        store(&conn, &enc, "old.example", "user", "pw", None, None, None).unwrap();

        assert!(
            !is_protected(&conn),
            "an unwrapped key is not protection and must not read as it"
        );
        let again = vault_encryption(&conn).unwrap();
        assert_eq!(get(&conn, &again, "old.example").unwrap()[0].password, "pw");
    }

    #[test]
    fn the_same_passphrase_and_salt_always_give_the_same_key() {
        // If it did not, a vault would open once and never again.
        let salt = [7u8; 16];
        let a = derive_kek("passphrase", &salt).unwrap();
        let b = derive_kek("passphrase", &salt).unwrap();
        assert_eq!(a, b);

        // And a different salt must give a different key, or two vaults with the same passphrase
        // would share one.
        let c = derive_kek("passphrase", &[9u8; 16]).unwrap();
        assert_ne!(a, c);
    }

    #[test]
    fn an_empty_passphrase_is_refused() {
        let _serial = serial();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        lock();
        assert!(set_passphrase(&conn, "   ").is_err());
    }

    #[test]
    fn test_store_and_get() {
        let (conn, enc) = setup();
        store(
            &conn,
            &enc,
            "github.com",
            "user123",
            "pass456",
            Some("https://github.com"),
            None,
            None,
        )
        .unwrap();
        let entries = get(&conn, &enc, "github.com").unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].username, "user123");
        assert_eq!(entries[0].password, "pass456");
        assert_eq!(entries[0].url.as_deref(), Some("https://github.com"));
    }

    #[test]
    fn test_upsert() {
        let (conn, enc) = setup();
        store(
            &conn,
            &enc,
            "gmail",
            "old@gmail.com",
            "old_pass",
            None,
            None,
            None,
        )
        .unwrap();
        store(
            &conn,
            &enc,
            "gmail",
            "new@gmail.com",
            "new_pass",
            None,
            None,
            None,
        )
        .unwrap();
        let entries = get(&conn, &enc, "gmail").unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].username, "new@gmail.com");
        assert_eq!(entries[0].password, "new_pass");
    }

    #[test]
    fn test_list_no_passwords() {
        let (conn, enc) = setup();
        store(
            &conn,
            &enc,
            "github.com",
            "user",
            "secret",
            None,
            None,
            Some("dev"),
        )
        .unwrap();
        store(
            &conn,
            &enc,
            "gmail.com",
            "user@gmail.com",
            "secret2",
            None,
            None,
            Some("email"),
        )
        .unwrap();
        let list_entries = list(&conn).unwrap();
        assert_eq!(list_entries.len(), 2);
    }

    #[test]
    fn test_search() {
        let (conn, enc) = setup();
        store(&conn, &enc, "github.com", "u", "p", None, None, None).unwrap();
        store(&conn, &enc, "gitlab.com", "u", "p", None, None, None).unwrap();
        store(&conn, &enc, "gmail.com", "u", "p", None, None, None).unwrap();
        let results = search(&conn, &enc, "git").unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_delete() {
        let (conn, enc) = setup();
        store(&conn, &enc, "test", "u", "p", None, None, None).unwrap();
        let entries = get(&conn, &enc, "test").unwrap();
        assert!(delete(&conn, entries[0].id).unwrap());
        assert!(get(&conn, &enc, "test").unwrap().is_empty());
    }

    #[test]
    fn test_generate_password() {
        let p1 = generate_password(20, true);
        assert_eq!(p1.len(), 20);
        let p2 = generate_password(20, true);
        assert_ne!(p1, p2);

        let p_no_special = generate_password(16, false);
        assert_eq!(p_no_special.len(), 16);
        assert!(!p_no_special.contains('!') && !p_no_special.contains('@'));
    }

    #[test]
    fn test_wrong_key_cant_decrypt() {
        let (conn, enc) = setup();
        store(
            &conn,
            &enc,
            "secret_service",
            "admin",
            "super_secret",
            None,
            None,
            None,
        )
        .unwrap();

        let other_key = generate_key();
        let other_enc = EncryptionProvider::from_dek(&other_key);
        assert!(get(&conn, &other_enc, "secret_service").is_err());
    }

    #[test]
    fn test_pin_set_verify() {
        let _serial = serial();
        let (conn, _) = setup();
        assert!(!has_pin(&conn));

        set_pin(&conn, "1234").unwrap();
        assert!(has_pin(&conn));
        assert!(verify_pin(&conn, "1234"));
        assert!(!verify_pin(&conn, "wrong"));
    }

    #[test]
    fn test_pin_remove() {
        let _serial = serial();
        let (conn, _) = setup();
        set_pin(&conn, "9999").unwrap();
        assert!(has_pin(&conn));
        remove_pin(&conn).unwrap();
        assert!(!has_pin(&conn));
    }

    #[test]
    fn test_pin_change() {
        let _serial = serial();
        let (conn, _) = setup();
        set_pin(&conn, "old_pin").unwrap();
        assert!(verify_pin(&conn, "old_pin"));
        set_pin(&conn, "new_pin").unwrap();
        assert!(!verify_pin(&conn, "old_pin"));
        assert!(verify_pin(&conn, "new_pin"));
    }

    // ── More than one vault in a process ────────────────────────────
    //
    // The unwrapped key used to be one slot for the whole process, and every vault used whatever
    // sat in it. Each of these lost or refused data that way.

    /// With one vault unlocked, a second vault is read with its own key, and protecting it wraps
    /// its own key, so its entries survive under its own passphrase.
    #[test]
    fn a_second_vault_in_the_process_keeps_its_own_key() {
        let _serial = serial();
        lock();
        let b = Connection::open_in_memory().unwrap();
        init_tables(&b);
        let enc_b = vault_encryption(&b).unwrap();
        store(&b, &enc_b, "b.example", "bob", "b-secret", None, None, None).unwrap();

        let a = Connection::open_in_memory().unwrap();
        init_tables(&a);
        set_passphrase(&a, "passphrase for A").unwrap();
        let enc_a = vault_encryption(&a).unwrap();
        store(
            &a,
            &enc_a,
            "a.example",
            "alice",
            "a-secret",
            None,
            None,
            None,
        )
        .unwrap();

        // Used to fail with "decrypt failed": B was read with A's key.
        let enc_b = vault_encryption(&b).unwrap();
        assert_eq!(
            get(&b, &enc_b, "b.example").unwrap()[0].password,
            "b-secret"
        );

        // Used to wrap A's key into B and delete B's own: B's entries were gone for good.
        set_passphrase(&b, "passphrase for B").unwrap();
        lock();
        let enc_b = unlock(&b, "passphrase for B").unwrap();
        assert_eq!(
            get(&b, &enc_b, "b.example").unwrap()[0].password,
            "b-secret"
        );
        assert!(vault_encryption(&a).is_err(), "unlocking B must not open A");
        let enc_a = unlock(&a, "passphrase for A").unwrap();
        assert_eq!(
            get(&a, &enc_a, "a.example").unwrap()[0].password,
            "a-secret"
        );
        lock();
    }

    /// A locked vault has no key to keep, so a new passphrase would mean a new key and every
    /// entry orphaned. Refused; the entries stay readable under the old passphrase.
    #[test]
    fn changing_the_passphrase_of_a_locked_vault_is_refused() {
        let _serial = serial();
        lock();
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        set_passphrase(&conn, "the original").unwrap();
        let enc = vault_encryption(&conn).unwrap();
        store(&conn, &enc, "kept.example", "u", "kept", None, None, None).unwrap();
        lock();

        assert!(set_passphrase(&conn, "a new one").is_err());
        let enc = unlock(&conn, "the original").unwrap();
        assert_eq!(
            get(&conn, &enc, "kept.example").unwrap()[0].password,
            "kept"
        );
        lock();
    }

    /// Removing protection writes the vault's key into the file; it must be this vault's key, and
    /// a locked vault has none to write.
    #[test]
    fn removing_protection_never_writes_another_vaults_key() {
        let _serial = serial();
        lock();
        let b = Connection::open_in_memory().unwrap();
        init_tables(&b);
        set_passphrase(&b, "passphrase for B").unwrap();
        let enc_b = vault_encryption(&b).unwrap();
        store(&b, &enc_b, "b.example", "bob", "b-secret", None, None, None).unwrap();
        lock();

        let a = Connection::open_in_memory().unwrap();
        init_tables(&a);
        set_passphrase(&a, "passphrase for A").unwrap();

        assert!(remove_pin(&b).is_err(), "B is locked; A's key is not B's");
        assert!(is_protected(&b));
        let enc_b = unlock(&b, "passphrase for B").unwrap();
        assert_eq!(
            get(&b, &enc_b, "b.example").unwrap()[0].password,
            "b-secret"
        );
        lock();
    }

    // ── The key is never replaced by accident (#460) ────────────────

    /// A vault with one entry, and the key row as stored.
    fn vault_with_entry() -> (Connection, String) {
        let conn = Connection::open_in_memory().unwrap();
        init_tables(&conn);
        let enc = vault_encryption(&conn).unwrap();
        store(&conn, &enc, "kept.example", "u", "kept", None, None, None).unwrap();
        let key = stored(&conn, "vault_dek").unwrap();
        (conn, key)
    }

    fn stored(conn: &Connection, key: &str) -> Option<String> {
        rows(conn)
            .into_iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    /// Every row of the security table, whatever type its value has.
    fn rows(conn: &Connection) -> Vec<(String, String)> {
        let mut stmt = conn
            .prepare("SELECT key, CAST(value AS TEXT) FROM vault_security ORDER BY key")
            .unwrap();
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
        rows.map(|r| r.unwrap()).collect()
    }

    fn kept(conn: &Connection, enc: &EncryptionProvider) -> String {
        get(conn, enc, "kept.example").unwrap()[0].password.clone()
    }

    /// Store a row's value as a blob: reading it as text fails, though the bytes are all there.
    fn make_unreadable(conn: &Connection, key: &str) {
        conn.execute(
            "UPDATE vault_security SET value = CAST(value AS BLOB) WHERE key = ?1",
            [key],
        )
        .unwrap();
    }

    /// A read that failed used to count as "no key yet": a new key was written over the old one,
    /// the call answered Ok, and every entry was gone for good.
    #[test]
    fn a_key_that_cannot_be_read_is_not_replaced() {
        let _serial = serial();
        lock();
        let (conn, key) = vault_with_entry();
        make_unreadable(&conn, "vault_dek");
        let before = rows(&conn);

        assert!(vault_encryption(&conn).is_err());
        assert!(set_passphrase(&conn, "a passphrase").is_err());
        assert_eq!(rows(&conn), before);

        // Once the read works again, so does the vault.
        conn.execute(
            "UPDATE vault_security SET value = ?1 WHERE key = 'vault_dek'",
            [&key],
        )
        .unwrap();
        assert_eq!(kept(&conn, &vault_encryption(&conn).unwrap()), "kept");
    }

    /// The same for a key that reads but does not decode: protecting the vault used to throw it
    /// away and wrap a new one.
    #[test]
    fn a_damaged_key_is_not_replaced() {
        let _serial = serial();
        for damaged in ["not base64!", "c2hvcnQ="] {
            lock();
            let (conn, _) = vault_with_entry();
            conn.execute(
                "UPDATE vault_security SET value = ?1 WHERE key = 'vault_dek'",
                [damaged],
            )
            .unwrap();
            let before = rows(&conn);
            assert!(vault_encryption(&conn).is_err());
            assert!(set_passphrase(&conn, "a passphrase").is_err());
            assert_eq!(rows(&conn), before);
        }
    }

    /// A protected vault whose wrapped key cannot be read is not an empty vault: it used to get a
    /// second key in the clear, and to report that it had no PIN.
    #[test]
    fn a_wrapped_key_that_cannot_be_read_does_not_look_like_no_protection() {
        let _serial = serial();
        lock();
        let (conn, _) = vault_with_entry();
        set_passphrase(&conn, "the passphrase").unwrap();
        lock();
        make_unreadable(&conn, "dek_wrapped");
        let before = rows(&conn);

        assert!(vault_encryption(&conn).is_err());
        assert!(set_passphrase(&conn, "another").is_err());
        assert!(remove_pin(&conn).is_err());
        assert!(is_protected(&conn));
        assert!(!verify_pin(&conn, "anything"));
        assert_eq!(rows(&conn), before);
    }

    #[test]
    fn a_database_without_vault_tables_is_not_protected() {
        let conn = Connection::open_in_memory().unwrap();
        assert!(!is_protected(&conn));
    }

    /// The way it happens without any damage: another program holds the file for a moment.
    #[test]
    fn a_busy_file_does_not_cost_the_vault_its_key() {
        let _serial = serial();
        lock();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vault.db");
        let conn = Connection::open(&path).unwrap();
        init_tables(&conn);
        let enc = vault_encryption(&conn).unwrap();
        store(&conn, &enc, "kept.example", "u", "kept", None, None, None).unwrap();
        conn.busy_timeout(std::time::Duration::ZERO).unwrap();

        let other = Connection::open(&path).unwrap();
        let held =
            rusqlite::Transaction::new_unchecked(&other, rusqlite::TransactionBehavior::Exclusive)
                .unwrap();
        assert!(vault_encryption(&conn).is_err());
        assert!(set_passphrase(&conn, "a passphrase").is_err());
        held.commit().unwrap();

        assert_eq!(kept(&conn, &vault_encryption(&conn).unwrap()), "kept");
        set_passphrase(&conn, "a passphrase").unwrap();
        lock();
        assert_eq!(kept(&conn, &unlock(&conn, "a passphrase").unwrap()), "kept");
        lock();
    }

    /// Changing a passphrase writes a new salt and a new wrapped key. Stopping between the two
    /// used to leave a vault that neither passphrase opens.
    #[test]
    fn a_passphrase_change_that_fails_halfway_changes_nothing() {
        let _serial = serial();
        for failing in [
            "BEFORE INSERT ON vault_security WHEN NEW.key = 'dek_wrapped'",
            "BEFORE INSERT ON vault_security WHEN NEW.key = 'kdf'",
        ] {
            lock();
            let (conn, _) = vault_with_entry();
            set_passphrase(&conn, "the original").unwrap();
            let before = rows(&conn);
            conn.execute_batch(&format!(
                "CREATE TRIGGER stop {failing} BEGIN SELECT RAISE(ABORT, 'stopped'); END"
            ))
            .unwrap();

            assert!(set_passphrase(&conn, "a new one").is_err());
            assert_eq!(rows(&conn), before);
            assert!(conn.is_autocommit(), "no transaction left open");
            // Still open in this process, and still opened by the original afterwards.
            assert_eq!(kept(&conn, &vault_encryption(&conn).unwrap()), "kept");
            lock();
            assert_eq!(kept(&conn, &unlock(&conn, "the original").unwrap()), "kept");
        }
        lock();
    }

    #[test]
    fn removing_protection_that_fails_halfway_changes_nothing() {
        let _serial = serial();
        lock();
        let (conn, _) = vault_with_entry();
        set_passphrase(&conn, "the original").unwrap();
        let before = rows(&conn);
        conn.execute_batch(
            "CREATE TRIGGER stop BEFORE DELETE ON vault_security WHEN OLD.key = 'kdf_salt' \
             BEGIN SELECT RAISE(ABORT, 'stopped'); END",
        )
        .unwrap();

        assert!(remove_pin(&conn).is_err());
        assert_eq!(rows(&conn), before, "the key must not be left in the clear");
        lock();
        assert_eq!(kept(&conn, &unlock(&conn, "the original").unwrap()), "kept");
        lock();
    }

    /// Both work inside a transaction the caller already has open, and follow its outcome.
    #[test]
    fn protecting_a_vault_inside_a_transaction_follows_that_transaction() {
        let _serial = serial();
        lock();
        let (conn, _) = vault_with_entry();
        let outer = conn.unchecked_transaction().unwrap();
        set_passphrase(&conn, "a passphrase").unwrap();
        assert!(!conn.is_autocommit());
        outer.rollback().unwrap();
        assert!(!is_protected(&conn));
        assert_eq!(kept(&conn, &vault_encryption(&conn).unwrap()), "kept");
        lock();
    }

    /// Two programs opening a new vault together must end up with the same key.
    #[test]
    fn a_vault_opened_twice_at_once_gets_one_key() {
        let _serial = serial();
        lock();
        for _ in 0..20 {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("vault.db");
            init_tables(&Connection::open(&path).unwrap());
            let start = std::sync::Barrier::new(4);
            let sealed: Vec<String> = std::thread::scope(|scope| {
                let threads: Vec<_> = (0..4)
                    .map(|_| {
                        scope.spawn(|| {
                            let conn = Connection::open(&path).unwrap();
                            conn.busy_timeout(std::time::Duration::from_secs(30))
                                .unwrap();
                            start.wait();
                            let enc = vault_encryption(&conn).unwrap();
                            enc.encrypt_string("mine").unwrap()
                        })
                    })
                    .collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let enc = vault_encryption(&Connection::open(&path).unwrap()).unwrap();
            for text in &sealed {
                assert_eq!(enc.decrypt_string(text).unwrap(), "mine");
            }
        }
    }

    /// Another connection can store a key, or protect the vault, between this one finding no key
    /// and writing one. The first key wins, and a protected vault never gets one in the clear.
    #[test]
    fn a_first_key_never_lands_on_top_of_another() {
        let _serial = serial();
        lock();
        let (conn, key) = vault_with_entry();
        let dek = create_plain_dek(&conn).unwrap();
        assert_eq!(B64.encode(dek), key);

        set_passphrase(&conn, "a passphrase").unwrap();
        assert!(create_plain_dek(&conn).is_err());
        assert_eq!(stored(&conn, "vault_dek"), None);
        lock();
    }
}
