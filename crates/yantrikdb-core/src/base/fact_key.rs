//! Named facts (v56): the writer-declared `fact_key`.
//!
//! A fact key is a stable name a writer gives to one fact that changes over
//! time, such as `ct128/engine-version`. It is scoped by namespace. Every
//! version of the fact carries the same key, and the versions are joined by
//! ordinary `supersedes` links, so the current value is the version nobody
//! has superseded (the chain head). The key is a named pointer to that head,
//! not a second succession mechanism.
//!
//! The key travels in the record's metadata JSON as `fact_key`, and every
//! write path mirrors it into the plaintext `memories.fact_key` column from
//! the plaintext merged metadata. That keeps replication unchanged: a
//! follower derives the column from the op payload, as it does for
//! `confidence_basis`.
//!
//! The engine never derives, normalises beyond lowercase, or fuzzy-matches
//! keys: precision comes from keys being exact.
//!
//! **Encrypted stores:** the column is plaintext, like `namespace` and
//! `domain`. A key names a topic, so choose keys that do not themselves
//! carry a secret.

use crate::error::{Result, YantrikDbError};

/// The metadata field a writer sets to name the fact.
pub const FACT_KEY_FIELD: &str = "fact_key";

/// Shortest and longest accepted key, in bytes (keys are ASCII).
pub const FACT_KEY_MIN_LEN: usize = 3;
pub const FACT_KEY_MAX_LEN: usize = 128;

/// Why `key` is not a valid fact key, or None when it is. Expects the
/// already-lowercased form.
fn fact_key_problem(key: &str) -> Option<&'static str> {
    if key.len() < FACT_KEY_MIN_LEN {
        return Some("must be at least 3 characters");
    }
    if key.len() > FACT_KEY_MAX_LEN {
        return Some("must be at most 128 characters");
    }
    let mut chars = key.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return Some("must start with a letter or digit"),
    }
    if !chars
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '/' | '-'))
    {
        return Some("may contain only letters, digits and . _ / -");
    }
    None
}

/// Validate and canonicalise a caller-supplied fact key: trims surrounding
/// whitespace, lowercases, then requires `[a-z0-9][a-z0-9._/-]{2,127}`.
pub fn normalize_fact_key(key: &str) -> Result<String> {
    let canonical = key.trim().to_ascii_lowercase();
    match fact_key_problem(&canonical) {
        None => Ok(canonical),
        Some(reason) => Err(YantrikDbError::InvalidInput(format!(
            "invalid fact_key {key:?}: {reason} (expected [a-z0-9][a-z0-9._/-]{{2,127}}, \
             e.g. \"ct128/engine-version\")"
        ))),
    }
}

/// Validate and canonicalise a key prefix for enumeration
/// ([`crate::YantrikDB::fact_keys`]): trims, lowercases, then requires the
/// key alphabet and first character, without the minimum length. The empty
/// prefix is valid and matches every key.
pub fn normalize_fact_key_prefix(prefix: &str) -> Result<String> {
    let canonical = prefix.trim().to_ascii_lowercase();
    if canonical.is_empty() {
        return Ok(canonical);
    }
    // A prefix of up to three characters is checked as if padded to the
    // minimum key length, so every other rule is the key's own.
    let padded;
    let probe = if canonical.len() < FACT_KEY_MIN_LEN {
        padded = format!("{canonical:a<width$}", width = FACT_KEY_MIN_LEN);
        padded.as_str()
    } else {
        canonical.as_str()
    };
    match fact_key_problem(probe) {
        None => Ok(canonical),
        Some(reason) => Err(YantrikDbError::InvalidInput(format!(
            "invalid fact_key prefix {prefix:?}: {reason} (a prefix uses the key alphabet \
             [a-z0-9._/-] and starts with a letter or digit, e.g. \"work/\")"
        ))),
    }
}

/// The fact key a write declares in its merged metadata, strictly: absent or
/// JSON null is `None`; a non-string or invalid key is an error, so a writer
/// learns at write time that its key would never be found.
pub fn declared_fact_key(metadata: &serde_json::Value) -> Result<Option<String>> {
    match metadata.get(FACT_KEY_FIELD) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => normalize_fact_key(s).map(Some),
        Some(other) => Err(YantrikDbError::InvalidInput(format!(
            "invalid fact_key: expected a string, got {other}"
        ))),
    }
}

/// The value a write path binds into the `memories.fact_key` column. Lenient
/// (an invalid key binds NULL): the strict check runs before the write in
/// [`declared_fact_key`], and replication must apply a peer's op even if the
/// peer's validation differed.
pub fn fact_key_column_value(metadata: &serde_json::Value) -> Option<String> {
    declared_fact_key(metadata).ok().flatten()
}

/// Write the canonical key back into the metadata so the stored JSON and
/// the column agree (e.g. `" CT128/Engine "` becomes `"ct128/engine"`).
/// Returns the canonical key. A no-op when the metadata declares none.
pub fn canonicalize_fact_key_in(metadata: &mut serde_json::Value) -> Result<Option<String>> {
    let key = declared_fact_key(metadata)?;
    if let (Some(k), Some(obj)) = (key.as_ref(), metadata.as_object_mut()) {
        obj.insert(
            FACT_KEY_FIELD.to_string(),
            serde_json::Value::String(k.clone()),
        );
    }
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_the_documented_shape_and_lowercases() {
        assert_eq!(
            normalize_fact_key("ct128/engine-version").unwrap(),
            "ct128/engine-version"
        );
        assert_eq!(
            normalize_fact_key("  CT128/Engine_v.2 ").unwrap(),
            "ct128/engine_v.2"
        );
        assert_eq!(normalize_fact_key("abc").unwrap(), "abc");
        assert_eq!(normalize_fact_key(&"a".repeat(128)).unwrap().len(), 128);
    }

    #[test]
    fn refuses_everything_outside_the_shape() {
        for bad in [
            "",
            "ab",
            " a ",
            "-abc",
            "/abc",
            ".abc",
            "a b c",
            "abc!",
            "ab\u{e9}c",
            "ab\nc",
            "ABC\u{212a}",
        ] {
            assert!(
                normalize_fact_key(bad).is_err(),
                "{bad:?} should be refused"
            );
        }
        assert!(normalize_fact_key(&"a".repeat(129)).is_err());
    }

    #[test]
    fn a_prefix_uses_the_key_alphabet_without_the_minimum_length() {
        assert_eq!(normalize_fact_key_prefix("").unwrap(), "");
        assert_eq!(normalize_fact_key_prefix("   ").unwrap(), "");
        assert_eq!(normalize_fact_key_prefix("w").unwrap(), "w");
        assert_eq!(normalize_fact_key_prefix(" Work/ ").unwrap(), "work/");
        assert_eq!(
            normalize_fact_key_prefix("work/engine/status").unwrap(),
            "work/engine/status"
        );
        assert_eq!(
            normalize_fact_key_prefix(&"a".repeat(128)).unwrap().len(),
            128
        );
        for bad in [
            "/",
            "-w",
            ".",
            "a b",
            "work/%",
            "work/_\u{e9}",
            "a\nb",
            "w*",
        ] {
            assert!(
                normalize_fact_key_prefix(bad).is_err(),
                "{bad:?} should be refused"
            );
        }
        assert!(normalize_fact_key_prefix(&"a".repeat(129)).is_err());
    }

    #[test]
    fn declared_key_is_strict_and_column_value_is_lenient() {
        assert_eq!(declared_fact_key(&json!({})).unwrap(), None);
        assert_eq!(declared_fact_key(&json!({"fact_key": null})).unwrap(), None);
        assert_eq!(
            declared_fact_key(&json!({"fact_key": "Host/IP"}))
                .unwrap()
                .as_deref(),
            Some("host/ip")
        );
        assert!(declared_fact_key(&json!({"fact_key": 7})).is_err());
        assert!(declared_fact_key(&json!({"fact_key": "x"})).is_err());
        assert_eq!(fact_key_column_value(&json!({"fact_key": "x"})), None);
        assert_eq!(fact_key_column_value(&json!({"fact_key": 7})), None);
        assert_eq!(
            fact_key_column_value(&json!({"fact_key": "Host/IP"})).as_deref(),
            Some("host/ip")
        );
    }

    #[test]
    fn canonicalize_rewrites_the_metadata() {
        let mut md = json!({"fact_key": " Host/IP ", "other": 1});
        assert_eq!(
            canonicalize_fact_key_in(&mut md).unwrap().as_deref(),
            Some("host/ip")
        );
        assert_eq!(md["fact_key"], "host/ip");
        assert_eq!(md["other"], 1);
        let mut none = json!({"other": 1});
        assert_eq!(canonicalize_fact_key_in(&mut none).unwrap(), None);
        assert_eq!(none, json!({"other": 1}));
        assert!(canonicalize_fact_key_in(&mut json!({"fact_key": "x"})).is_err());
    }
}
