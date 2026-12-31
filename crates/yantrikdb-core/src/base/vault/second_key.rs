//! A second way into a protected vault: the same data key, wrapped under a key the caller holds.
//!
//! For a program that has derived a key of its own from the passphrase the person typed somewhere
//! else (the disk's password at the start of a machine, say) and wants the vault to open with it,
//! without keeping the passphrase. The caller answers for how that key was derived: it is used as
//! it is, so one that is easier to guess than the passphrase's own makes the vault easier to guess.
//!
//! A second key belongs to the passphrase it was made beside. [`super::set_passphrase`] and
//! [`super::remove_pin`] remove every one of them, and each is sealed together with the salt and the
//! wrapped key it was made for, so one that is left behind (by an engine from before this, which
//! does not know the row) opens nothing once the passphrase has changed.

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use rusqlite::Connection;

use super::{atomically, held_key, hold_key, read_row, write_row};
use crate::encryption::EncryptionProvider;
use crate::error::{Result, YantrikDbError};

/// The rows are `dek_wrapped:<label>`.
const ROW: &str = "dek_wrapped:";
const DOMAIN: &[u8] = b"yantrikdb vault second key 1";
const LONGEST_LABEL: usize = 32;

/// Let `key` open this vault too, under the name `label`; a key of that name is replaced.
///
/// Only for a vault that has a passphrase and is open in this process.
pub fn wrap_for(conn: &Connection, label: &str, key: &[u8; 32]) -> Result<()> {
    let row = row(label)?;
    atomically(conn, || {
        let this = Passphrase::of(conn)?.ok_or_else(|| refused("this vault has no passphrase"))?;
        let mut dek =
            held_key(conn)?.ok_or_else(|| refused("unlock the vault before adding a key to it"))?;
        let sealed = EncryptionProvider::from_dek(key).encrypt_bytes_bound(&dek, &this.seal(label));
        dek.fill(0);
        write_row(conn, &row, &B64.encode(sealed?))
    })
}

/// Whether `key` opens this vault under `label`. The vault stays as it is, open or locked.
///
/// False when there is no such key, when it is another one, and when the passphrase has changed
/// since; an error only when the file could not be read.
pub fn opens_for(conn: &Connection, label: &str, key: &[u8; 32]) -> Result<bool> {
    let opened = unwrap(conn, label, key)?;
    Ok(opened.map(|(_, mut dek)| dek.fill(0)).is_some())
}

/// Open the vault with a second key, and keep the data key for this process, as
/// [`super::unlock`] does with the passphrase.
pub fn unlock_for(conn: &Connection, label: &str, key: &[u8; 32]) -> Result<EncryptionProvider> {
    let Some((salt, mut dek)) = unwrap(conn, label, key)? else {
        return Err(refused("this key does not open the vault"));
    };
    let provider = EncryptionProvider::from_dek(&dek);
    hold_key(salt, dek);
    dek.fill(0);
    Ok(provider)
}

/// Remove every second key. Part of changing or removing the passphrase, and called inside its
/// savepoint.
pub(super) fn forget_all(conn: &Connection) -> Result<()> {
    conn.execute(
        "DELETE FROM vault_security WHERE substr(key, 1, ?1) = ?2",
        rusqlite::params![ROW.len() as i64, ROW],
    )?;
    Ok(())
}

/// The data key, and the salt it was sealed together with. A key is held under that salt and never
/// under one read on its own: had another vault's rows come in between, its key would stand for
/// this vault, and the next change of the passphrase would wrap it in the place of the right one.
fn unwrap(conn: &Connection, label: &str, key: &[u8; 32]) -> Result<Option<(String, [u8; 32])>> {
    let row = row(label)?;
    let (Some(this), Some(sealed)) = (Passphrase::of(conn)?, read_row(conn, &row)?) else {
        return Ok(None);
    };
    let Ok(sealed) = B64.decode(sealed) else {
        return Ok(None);
    };
    let provider = EncryptionProvider::from_dek(key);
    let Ok(mut plain) = provider.decrypt_bytes_bound(&sealed, &this.seal(label)) else {
        return Ok(None);
    };
    let dek = <[u8; 32]>::try_from(plain.as_slice()).ok();
    plain.fill(0);
    Ok(dek.map(|dek| (this.salt, dek)))
}

/// The passphrase's own rows as they are now.
struct Passphrase {
    salt: String,
    wrapped: String,
}

impl Passphrase {
    /// `None` when the vault has no passphrase.
    fn of(conn: &Connection) -> Result<Option<Passphrase>> {
        let (salt, wrapped) = (read_row(conn, "kdf_salt")?, read_row(conn, "dek_wrapped")?);
        Ok(salt
            .zip(wrapped)
            .map(|(salt, wrapped)| Passphrase { salt, wrapped }))
    }

    /// What a second key of this passphrase is sealed together with: its label and these rows, each
    /// with its length, so that no two sets of values read the same.
    fn seal(&self, label: &str) -> Vec<u8> {
        let mut seal = DOMAIN.to_vec();
        for part in [label, &self.salt, &self.wrapped] {
            seal.extend_from_slice(&(part.len() as u64).to_be_bytes());
            seal.extend_from_slice(part.as_bytes());
        }
        seal
    }
}

fn row(label: &str) -> Result<String> {
    let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-';
    if label.is_empty() || label.len() > LONGEST_LABEL || !label.chars().all(plain) {
        return Err(refused(
            "a key's label is up to 32 lower-case letters, digits and dashes",
        ));
    }
    Ok(format!("{ROW}{label}"))
}

fn refused(why: &str) -> YantrikDbError {
    YantrikDbError::Encryption(why.into())
}

#[cfg(test)]
mod tests;
