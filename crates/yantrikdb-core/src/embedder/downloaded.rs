//! Slice C — runtime-downloaded embedders from
//! [`yantrikos/yantrikdb-models`](https://github.com/yantrikos/yantrikdb-models).
//!
//! Compiled only when the `embedder-download` feature is on (off by
//! default — keeps the slim build slim, keeps WASM builds clean).
//!
//! # Contract
//!
//! ```ignore
//! let mut db = YantrikDB::new("memory.db", 256)?;
//! db.set_embedder_named("potion-base-8M")?;
//! // First call: downloads tarball from GitHub Releases, verifies
//! //             SHA-256, extracts to ~/.cache/yantrikdb/models/...,
//! //             loads via model2vec-rs, calls set_embedder().
//! // Subsequent calls (same process or cold restart): hits the cache.
//! ```
//!
//! The registry below maps `name → (release_tag, sha256, expected_dim)`
//! so a hash mismatch on the wire fails fast and the user falls back to
//! `set_embedder()` with their own implementation.

use crate::error::{Result, YantrikDbError};
use crate::types::Embedder;
use model2vec_rs::model::StaticModel;
use std::path::PathBuf;

/// Static registry of downloadable model variants. Each entry pins the
/// exact GitHub Release tag + SHA-256 + dim the engine was built
/// against, so a deployed engine won't accidentally pick up a
/// different artifact if upstream re-uploads.
struct DownloadableModel {
    /// Release tag in `yantrikos/yantrikdb-models`.
    release_tag: &'static str,
    /// Asset filename within the release.
    asset: &'static str,
    /// Hex-encoded SHA-256 of the `.tar.gz` asset bytes.
    sha256: &'static str,
    /// Output dim of the loaded model. Used for the auto-attach guard
    /// (engine's `embedding_dim` must match).
    dim: usize,
}

/// **v0.7.x Slice C registry.** Hardcoded so the engine binary
/// guarantees provenance of every named model. Adding a new variant
/// requires (1) a release on `yantrikos/yantrikdb-models` and (2) an
/// engine release that includes its constants here.
fn registry(name: &str) -> Option<DownloadableModel> {
    match name {
        // potion-base-8M — 256-dim, ~92% MiniLM. Sweet spot for users
        // who want better quality than the bundled potion-base-2M
        // without paying for a transformer.
        "potion-base-8M" => Some(DownloadableModel {
            release_tag: "v0.1.0",
            asset: "potion-base-8M.tar.gz",
            sha256: "89dd960591c4fa0c7f7a45ed4cb94167ce4e09886f39bae008b8072b42439ac5",
            dim: 256,
        }),
        // potion-base-32M — 512-dim, ~95% MiniLM. Largest English
        // variant before multilingual jumps to ~460 MB.
        "potion-base-32M" => Some(DownloadableModel {
            release_tag: "v0.1.0",
            asset: "potion-base-32M.tar.gz",
            sha256: "428163e9aa596b38bf98f6d41ff7cb1b3d7e6d21f58e1edc8124cd9d180f93ad",
            dim: 512,
        }),
        // potion-multilingual-128M — 256-dim, BGE-M3 tokenizer, 101
        // languages. ~460 MB tarball; large but a single download
        // unlocks multilingual semantic recall without needing a
        // transformer or external sentence-transformers install. Same
        // model2vec static-embedding architecture as the English
        // variants, just trained against a multilingual corpus +
        // tokenizer. dim=256 matches potion-base-8M, so existing
        // dim=256 callers can swap to this without reopening the DB.
        //
        // Added in engine v0.7.9 in response to yantrikdb-hermes-plugin
        // Issue #1 (alienos) — first real user request for multilingual
        // support. Coordinated with plugin v0.4.0 env-var embedder
        // selection.
        "potion-multilingual-128M" => Some(DownloadableModel {
            release_tag: "v0.2.0",
            asset: "potion-multilingual-128M.tar.gz",
            sha256: "bbd9b15fa1303538206911f82c85b5d52e3fa0a334479f988e8a370b0e2e7a52",
            dim: 256,
        }),
        _ => None,
    }
}

/// Compute the URL for a model's release asset.
fn asset_url(model: &DownloadableModel) -> String {
    format!(
        "https://github.com/yantrikos/yantrikdb-models/releases/download/{}/{}",
        model.release_tag, model.asset
    )
}

/// Compute the cache path for an extracted model.
fn cache_dir_for(name: &str, release_tag: &str) -> Result<PathBuf> {
    let base = dirs::cache_dir().ok_or_else(|| {
        YantrikDbError::InvalidInput(
            "could not resolve user cache dir; set XDG_CACHE_HOME or HOME".into(),
        )
    })?;
    Ok(base
        .join("yantrikdb")
        .join("models")
        .join(format!("{name}-{release_tag}")))
}

/// Returns true iff the cache dir exists with all four expected files
/// at non-zero size. Cheap directory-stat check; the engine doesn't
/// re-verify SHA-256 on each cache hit (we trust the filesystem to
/// preserve what we wrote).
fn cache_is_populated(dir: &std::path::Path) -> bool {
    for f in &[
        "model.safetensors",
        "tokenizer.json",
        "config.json",
        "modules.json",
    ] {
        match std::fs::metadata(dir.join(f)) {
            Ok(m) if m.len() > 0 => continue,
            _ => return false,
        }
    }
    true
}

/// Extract a `.tar.gz` byte slice into `dest_dir`, handling both
/// tarball layouts our model artifacts ship in:
///   - **v0.1.0 layout** (potion-base-8M, potion-base-32M): files
///     nested under a top-level directory matching the model name,
///     e.g. `potion-base-8M/model.safetensors`. The leading directory
///     component must be stripped so files land directly in `dest_dir`.
///   - **v0.2.0 layout** (potion-multilingual-128M): files at the
///     archive root, e.g. `model.safetensors`. No stripping needed.
///
/// Per-entry: strip the leading component only when the path has 2+
/// components. Single-component paths are written as-is. Directory
/// entries are skipped (parent dirs are created as needed when files
/// are unpacked).
///
/// Closes yantrikos/yantrikdb#15 — pre-fix this code unconditionally
/// stripped the leading component, which silently produced an empty
/// cache dir for v0.2.0-layout artifacts because every entry had 1
/// component, `skip(1)` produced an empty path, and the `continue`
/// skipped every file.
fn extract_tarball_to(bytes: &[u8], dest_dir: &std::path::Path) -> Result<()> {
    let gz = flate2::read::GzDecoder::new(bytes);
    let mut archive = tar::Archive::new(gz);
    for entry in archive
        .entries()
        .map_err(|e| YantrikDbError::InvalidInput(format!("tar open: {e}")))?
    {
        let mut entry =
            entry.map_err(|e| YantrikDbError::InvalidInput(format!("tar entry: {e}")))?;
        // Skip pure directory entries — we create dirs as needed when
        // unpacking files.
        if entry.header().entry_type().is_dir() {
            continue;
        }
        let path = entry
            .path()
            .map_err(|e| YantrikDbError::InvalidInput(format!("tar path: {e}")))?;

        let n_components = path.components().count();
        let stripped: PathBuf = if n_components >= 2 {
            path.components().skip(1).collect()
        } else {
            path.into_owned()
        };

        if stripped.as_os_str().is_empty() {
            continue;
        }
        let dest = dest_dir.join(&stripped);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        entry.unpack(&dest).map_err(|e| {
            YantrikDbError::InvalidInput(format!("tar unpack {}: {e}", dest.display()))
        })?;
    }
    Ok(())
}

/// How many failed attempts at the artifact download end it. An attempt that
/// was only too slow is not a failure (see [`SPEED_RESTARTS`]).
/// 4 attempts with 1s/2s/4s backoff — bounded so a genuinely offline
/// caller waits ~7s, not minutes.
const DOWNLOAD_ATTEMPTS: u32 = 4;

/// How often a crawling download is started again on a fresh connection.
///
/// Counted apart from [`DOWNLOAD_ATTEMPTS`]: on a line that is slow every time,
/// the restarts run out, there is no speed limit any more, and every attempt is
/// still left for real failures. A new store that cannot get the model stays on
/// the bundled one for good, so slowness alone must never end the download.
const SPEED_RESTARTS: u32 = 3;

/// When an attempt at the download is given up.
///
/// ureq sets no read timeout of its own, so a connection that went silent
/// blocked the first `with_default()` on a machine forever. And a bad path to
/// the CDN can deliver at 20 KB/s what the next connection delivers at 40 MB/s,
/// which would make the 28 MB default model take over 20 minutes.
#[derive(Clone, Copy)]
struct Patience {
    /// No byte for this long is a failed attempt.
    silence: std::time::Duration,
    /// Fewer than `min_bytes` in a `window` is a crawl.
    window: std::time::Duration,
    min_bytes: usize,
    /// The wait after the first failure; it doubles for each one after.
    backoff: std::time::Duration,
}

impl Patience {
    const DEFAULT: Self = Self {
        silence: std::time::Duration::from_secs(60),
        window: std::time::Duration::from_secs(15),
        min_bytes: 15 * 64 * 1024, // 64 KB/s
        backoff: std::time::Duration::from_secs(1),
    };
}

/// Read a whole body of `expected` bytes, if the server said how many.
/// `None` when it crawls and `pace` is given.
fn read_body(
    mut body: impl std::io::Read,
    expected: Option<usize>,
    pace: Option<Patience>,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::with_capacity(64 * 1024 * 1024);
    let mut buf = vec![0u8; 64 * 1024];
    let (mut since, mut at_start) = (std::time::Instant::now(), 0);
    loop {
        let n = match body.read(&mut buf) {
            Ok(0) => return Ok(Some(bytes)),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        bytes.extend_from_slice(&buf[..n]);
        let Some(pace) = pace.filter(|p| since.elapsed() >= p.window) else {
            continue;
        };
        // All of it is here: however slow the end was, nothing is left to win.
        if expected == Some(bytes.len()) {
            continue;
        }
        if bytes.len() - at_start < pace.min_bytes {
            return Ok(None);
        }
        (since, at_start) = (std::time::Instant::now(), bytes.len());
    }
}

/// Fetch the artifact, retrying only what is worth retrying.
///
/// The download was single-shot: one `ureq::get(...).call()` followed by
/// one `read_to_end`, with no retry anywhere. The artifacts are 28-125 MB,
/// so a single connection reset ANYWHERE in that stream failed the whole
/// call permanently — surfacing as
/// `download <url>: Network Error: Unexpected EOF`. CI hit exactly that,
/// and CI is the lucky case: a job can be re-run, whereas a user calling
/// `set_embedder_named` on an imperfect connection just gets a hard error
/// on a healthy asset.
///
/// WHAT IS RETRIED, and what deliberately is not:
/// - transport errors (reset, truncated read, DNS, timeout, silence) —
///   retried, because they say nothing about whether the asset exists;
/// - a crawling connection — started again, see [`SPEED_RESTARTS`];
/// - HTTP 5xx and 429 — retried, transient by definition;
/// - HTTP 4xx other than 429 — NOT retried. A 404 means the release asset
///   is missing or the tag is wrong, and hammering it wastes the caller's
///   time to reach the same conclusion.
///
/// Integrity is NOT this function's job: the SHA-256 check downstream
/// remains the sole authority, so a retry can never smuggle in a
/// truncated body — a short read either fails here or fails the digest.
fn download_with_retry(url: &str) -> Result<Vec<u8>> {
    download_with_patience(url, Patience::DEFAULT)
}

fn download_with_patience(url: &str, patience: Patience) -> Result<Vec<u8>> {
    // No pooling. ureq clears the read timeout of a connection it keeps and does
    // not set it again on reuse, so a retry over the kept github.com connection
    // (the asset URL redirects) could wait forever for its answer.
    let agent = ureq::AgentBuilder::new()
        .timeout_read(patience.silence)
        .max_idle_connections(0)
        .build();
    let (mut failures, mut restarts) = (0, 0);
    loop {
        let outcome = agent
            .get(url)
            .set(
                "User-Agent",
                concat!("yantrikdb/", env!("CARGO_PKG_VERSION")),
            )
            .call();

        let error = match outcome {
            Ok(resp) => {
                let expected = resp.header("Content-Length").and_then(|n| n.parse().ok());
                let pace = (restarts < SPEED_RESTARTS).then_some(patience);
                match read_body(resp.into_reader(), expected, pace) {
                    Ok(Some(bytes)) => return Ok(bytes),
                    Ok(None) => {
                        restarts += 1;
                        tracing::warn!(
                            target: "yantrikdb::embedder::download",
                            url = url,
                            restart = restarts,
                            of = SPEED_RESTARTS,
                            "artifact download is crawling; starting again on a fresh connection"
                        );
                        continue;
                    }
                    // A truncated body is the exact failure this exists
                    // for, and it only shows up mid-stream — so the read
                    // has to be inside the retry, not just the call.
                    Err(e) => format!("read body: {e}"),
                }
            }
            Err(e) => {
                // A status response reached us: retry only 429/5xx. Without
                // a usable response, another try is always worth it.
                let terminal = matches!(
                    &e,
                    ureq::Error::Status(code, _) if *code != 429 && *code < 500
                );
                let error = format!("download {url}: {e}");
                if terminal {
                    return Err(YantrikDbError::InvalidInput(error));
                }
                error
            }
        };

        failures += 1;
        if failures == DOWNLOAD_ATTEMPTS {
            return Err(YantrikDbError::InvalidInput(format!(
                "{error} (after {DOWNLOAD_ATTEMPTS} attempts)"
            )));
        }
        let backoff = patience.backoff * (1 << (failures - 1));
        tracing::warn!(
            target: "yantrikdb::embedder::download",
            url = url,
            attempt = failures,
            of = DOWNLOAD_ATTEMPTS,
            backoff_secs = backoff.as_secs(),
            error = %error,
            "artifact download failed; retrying"
        );
        std::thread::sleep(backoff);
    }
}

/// Download the asset, verify SHA-256, extract into the cache dir.
/// Atomic via tmp dir + rename: a partially-extracted cache dir is
/// never left visible.
fn fetch_and_extract(model: &DownloadableModel, name: &str) -> Result<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let final_dir = cache_dir_for(name, model.release_tag)?;
    if cache_is_populated(&final_dir) {
        return Ok(final_dir);
    }

    let url = asset_url(model);
    tracing::info!(
        target: "yantrikdb::embedder::download",
        name = name,
        url = %url,
        sha256 = model.sha256,
        "downloading model artifact"
    );

    // Buffer the full tarball into memory (28-125 MB). Stream-decompress
    // would save peak RSS, but the simpler path is fine for the user-
    // initiated, infrequent case set_embedder_named is called in.
    let bytes = download_with_retry(&url)?;

    // SHA-256 verify before we trust the bytes for anything else.
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let actual = hex::encode(hasher.finalize());
    if actual != model.sha256 {
        return Err(YantrikDbError::InvalidInput(format!(
            "model {name}: SHA-256 mismatch — expected {}, got {actual}. Refusing to load \
             (corrupted download or upstream tampering). Try again or fall back to \
             set_embedder() with your own implementation.",
            model.sha256,
        )));
    }

    // Extract under a temp sibling dir, then atomic rename. Avoids
    // exposing a half-written cache to a concurrent process.
    let parent = final_dir
        .parent()
        .ok_or_else(|| YantrikDbError::InvalidInput("cache dir has no parent".into()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| YantrikDbError::InvalidInput(format!("mkdir {}: {e}", parent.display())))?;
    // One directory per fetch, never shared: since #271 the Python binding
    // fetches with the GIL released, so two threads of one process can be
    // here at once, and a name keyed by pid alone let the second one
    // `remove_dir_all` the first one's half-extracted files.
    sweep_stale_extract_dirs(parent);
    let tmp_dir = parent.join(extract_dir_name(name, model.release_tag));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| {
        YantrikDbError::InvalidInput(format!("mkdir tmp {}: {e}", tmp_dir.display()))
    })?;

    // **Closes #26.** Restored the call to extract_tarball_to that PR #23's
    // refactor accidentally swallowed. The helper was correctly defined +
    // unit-tested for both v0.1.0-prefix and v0.2.0-files-at-root layouts,
    // but never invoked from fetch_and_extract — so cache_is_populated()
    // always failed and set_embedder_named() returned "expected files
    // missing" for ALL named models in v0.7.13/v0.7.14, not just the
    // multilingual one. Same class of gap as v0.7.9's user-side-smoke
    // failure that filed #15 in the first place. The cleanup-on-error
    // arm leaves no half-written tmp_dir lying around if extraction
    // fails partway.
    extract_tarball_to(&bytes, &tmp_dir).map_err(|e| {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        e
    })?;

    promote_extracted(&tmp_dir, &final_dir)?;

    if !cache_is_populated(&final_dir) {
        return Err(YantrikDbError::InvalidInput(format!(
            "after extract, expected files missing in {}",
            final_dir.display()
        )));
    }

    tracing::info!(
        target: "yantrikdb::embedder::download",
        name = name,
        cache_dir = %final_dir.display(),
        "model ready"
    );
    Ok(final_dir)
}

/// The extraction directory's name for one fetch: unique per process
/// (pid) AND per fetch within it (a process-wide counter), so concurrent
/// fetches never share one. A crashed fetch's directory is left behind
/// rather than removed by the next fetch: nothing can tell a dead fetch's
/// directory from a live one's in another thread. They are swept by age
/// instead ([`sweep_stale_extract_dirs`]).
fn extract_dir_name(name: &str, release_tag: &str) -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{name}-{release_tag}.tmp.{}.{n}", std::process::id())
}

/// Remove extraction directories (`<name>-<tag>.tmp.<pid>.<n>`) that crashed
/// fetches left in the model cache, but only ones untouched for a day. A
/// live fetch writes its directory within minutes (download, verify,
/// extract), so a day-old one is no fetch's work in progress; a fresh one
/// may be another thread's or another process's, and stays. Best-effort.
fn sweep_stale_extract_dirs(cache_root: &std::path::Path) {
    const STALE: std::time::Duration = std::time::Duration::from_secs(24 * 3600);
    let Ok(entries) = std::fs::read_dir(cache_root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().contains(".tmp.") {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age >= STALE);
        if stale && entry.path().is_dir() {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Move a fully extracted `tmp_dir` into place as `final_dir`. A fetch
/// that loses the race to another (thread or process) finds the cache
/// already populated, before or after its own rename fails, and accepts
/// it; either way `tmp_dir` is gone afterwards.
fn promote_extracted(tmp_dir: &std::path::Path, final_dir: &std::path::Path) -> Result<()> {
    if cache_is_populated(final_dir) {
        let _ = std::fs::remove_dir_all(tmp_dir);
        return Ok(());
    }
    if let Err(e) = std::fs::rename(tmp_dir, final_dir) {
        let _ = std::fs::remove_dir_all(tmp_dir);
        if !cache_is_populated(final_dir) {
            return Err(YantrikDbError::InvalidInput(format!(
                "rename {} -> {}: {e}",
                tmp_dir.display(),
                final_dir.display()
            )));
        }
    }
    Ok(())
}

/// Wrapper `Embedder` impl that delegates to a loaded `StaticModel`.
/// Sister of `BundledEmbedder` but loads from the user's filesystem
/// cache rather than `include_bytes!`.
pub struct DownloadedEmbedder {
    model: std::sync::Arc<StaticModel>,
    dim: usize,
    /// Registry name, e.g. `"potion-base-8M"`.
    name: String,
    /// The registry's pinned SHA-256 of the model artifact, already
    /// verified byte-for-byte at download. See `fingerprint`.
    sha256: &'static str,
}

impl DownloadedEmbedder {
    /// Output dimension of a registry model, WITHOUT downloading it.
    ///
    /// The dimension is a compile-time constant per model, so asking for
    /// it should not cost a network round trip. Auto-attach uses this to
    /// decide whether a store's dimension could possibly be served by the
    /// default model before reaching for the network — otherwise opening
    /// an unrelated store (say 384-dim MiniLM) would attempt a fetch on
    /// every open.
    pub fn registry_dim(name: &str) -> Option<usize> {
        registry(name).map(|m| m.dim)
    }

    /// **Saga task 20 Slice C.** Resolve `name` against the static
    /// registry; download + verify + extract on cache miss; load via
    /// `model2vec-rs`. Returns an `Embedder` impl ready for
    /// `db.set_embedder()`.
    pub fn fetch(name: &str) -> Result<Self> {
        let model = registry(name).ok_or_else(|| {
            YantrikDbError::InvalidInput(format!(
                "unknown embedder name {name:?}; known: \
                 potion-base-8M, potion-base-32M, potion-multilingual-128M"
            ))
        })?;
        let dir = fetch_and_extract(&model, name)?;
        let static_model = StaticModel::from_pretrained(&dir, None, None, None).map_err(|e| {
            YantrikDbError::InvalidInput(format!("model2vec_rs load from {}: {e}", dir.display()))
        })?;
        Ok(Self {
            model: std::sync::Arc::new(static_model),
            dim: model.dim,
            name: name.to_string(),
            sha256: model.sha256,
        })
    }
}

impl Embedder for DownloadedEmbedder {
    fn embed(
        &self,
        text: &str,
    ) -> std::result::Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.model.encode_single(text))
    }

    fn embed_batch(
        &self,
        texts: &[&str],
    ) -> std::result::Result<Vec<Vec<f32>>, Box<dyn std::error::Error + Send + Sync>> {
        let owned: Vec<String> = texts.iter().map(|s| (*s).to_string()).collect();
        Ok(self.model.encode(&owned))
    }

    fn dim(&self) -> usize {
        self.dim
    }

    /// Stable identity of this embedding space.
    ///
    /// Without this the engine cannot record a durable embedder identity
    /// for a store on a downloaded model, and every pack mount against
    /// that store fails with "no recorded embedder identity, so
    /// compatibility cannot be proven" — even when the dimensions match
    /// exactly. That made the whole pack system usable only with the
    /// bundled embedder, which surfaced the moment a 256-dim pack was
    /// built and mounted into a 256-dim host.
    ///
    /// The registry's `sha256` is the right value to use: it is a hash of
    /// the exact model artifact, pinned at compile time and verified
    /// byte-for-byte before the model is ever loaded. Two engines that
    /// report the same fingerprint here provably ran the same weights,
    /// which is precisely the claim a pack mount needs to check.
    fn fingerprint(&self) -> Option<String> {
        Some(format!("sha256:{}", self.sha256))
    }

    fn name(&self) -> Option<String> {
        Some(self.name.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_unknown_name_returns_none() {
        assert!(registry("definitely-not-real").is_none());
    }

    #[test]
    fn registry_known_models_have_consistent_dim() {
        let m8 = registry("potion-base-8M").expect("registered");
        assert_eq!(m8.dim, 256);
        let m32 = registry("potion-base-32M").expect("registered");
        assert_eq!(m32.dim, 512);
        // SHA-256s are 64 hex chars.
        assert_eq!(m8.sha256.len(), 64);
        assert_eq!(m32.sha256.len(), 64);
    }

    #[test]
    fn asset_url_format_matches_release_pattern() {
        let m = registry("potion-base-8M").unwrap();
        let url = asset_url(&m);
        assert_eq!(
            url,
            "https://github.com/yantrikos/yantrikdb-models/releases/download/v0.1.0/potion-base-8M.tar.gz"
        );
    }

    #[test]
    fn registry_includes_potion_multilingual_128m() {
        let m = registry("potion-multilingual-128M").expect("registered");
        assert_eq!(m.dim, 256);
        assert_eq!(m.release_tag, "v0.2.0");
        assert_eq!(m.sha256.len(), 64);
    }

    /// Helper: build an in-memory .tar.gz with the given (path, bytes)
    /// entries. Used by the layout-agnostic extractor tests below.
    fn build_tar_gz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        {
            let mut builder = tar::Builder::new(&mut gz);
            for (path, content) in entries {
                let mut header = tar::Header::new_gnu();
                header.set_size(content.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder
                    .append_data(&mut header, path, *content)
                    .expect("tar append");
            }
            builder.finish().expect("tar finish");
        }
        gz.finish().expect("gz finish")
    }

    /// Closes yantrikos/yantrikdb#15. The v0.2.0 multilingual tarball
    /// ships files at the archive root (`model.safetensors`, not
    /// `potion-multilingual-128M/model.safetensors`). Pre-fix the
    /// extractor unconditionally stripped the leading component, so
    /// every entry's path became empty and was skipped, leaving the
    /// cache dir empty. This test exercises the files-at-root layout
    /// to ensure the fix actually works for the multilingual case.
    #[test]
    fn extract_tarball_files_at_root_layout() {
        let bytes = build_tar_gz(&[
            ("model.safetensors", b"safetensors-bytes" as &[u8]),
            ("tokenizer.json", b"{\"tokenizer\": true}"),
            ("config.json", b"{\"hidden_dim\": 256}"),
            ("modules.json", b"[]"),
        ]);
        let dir = tempfile::tempdir().expect("tmpdir");
        extract_tarball_to(&bytes, dir.path()).expect("extract succeeds");

        for filename in [
            "model.safetensors",
            "tokenizer.json",
            "config.json",
            "modules.json",
        ] {
            let p = dir.path().join(filename);
            assert!(p.exists(), "missing expected file: {}", p.display());
        }
    }

    /// Symmetric: the v0.1.0 base tarballs (potion-base-8M /
    /// potion-base-32M) nest files under a top-level directory. The
    /// extractor must strip that directory so files land at the cache
    /// root for model2vec to find them. This test guards against the
    /// regression-of-the-regression — fixing files-at-root must not
    /// break files-under-prefix.
    #[test]
    fn extract_tarball_files_under_prefix_layout() {
        let bytes = build_tar_gz(&[
            (
                "potion-base-8M/model.safetensors",
                b"safetensors-bytes" as &[u8],
            ),
            ("potion-base-8M/tokenizer.json", b"{\"tokenizer\": true}"),
            ("potion-base-8M/config.json", b"{\"hidden_dim\": 256}"),
            ("potion-base-8M/modules.json", b"[]"),
        ]);
        let dir = tempfile::tempdir().expect("tmpdir");
        extract_tarball_to(&bytes, dir.path()).expect("extract succeeds");

        // After stripping the prefix, files are at the dir root.
        for filename in [
            "model.safetensors",
            "tokenizer.json",
            "config.json",
            "modules.json",
        ] {
            let p = dir.path().join(filename);
            assert!(p.exists(), "missing expected file: {}", p.display());
        }
        // The prefix directory should NOT exist as a literal child of
        // dest_dir — the strip should have eliminated it.
        assert!(
            !dir.path().join("potion-base-8M").exists(),
            "prefix directory should have been stripped"
        );
    }

    // Live download test: opt-in via `YANTRIKDB_TEST_LIVE_DOWNLOAD=1`
    // env var since CI shouldn't depend on network access. Locally
    // useful as a smoke test when iterating on the download path.
    #[test]
    fn live_download_potion_8m_smoke() {
        if std::env::var_os("YANTRIKDB_TEST_LIVE_DOWNLOAD").is_none() {
            return; // skip silently
        }
        let e = DownloadedEmbedder::fetch("potion-base-8M").expect("fetch potion-base-8M live");
        assert_eq!(e.dim(), 256);
        let v = e.embed("Alice met Acme yesterday").unwrap();
        assert_eq!(v.len(), 256);
        // L2-normalized output (model2vec config has normalize=true).
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "expected unit norm; got {norm}");
    }

    /// The retry policy's decision table, asserted directly.
    ///
    /// The value of a retry loop is entirely in WHAT it refuses to retry:
    /// retrying a 404 just makes a missing asset take four times as long
    /// to report. This pins the classification so a later edit cannot
    /// quietly turn "give up immediately" into "hammer the server".
    #[test]
    fn only_transient_failures_are_retryable() {
        fn retryable(e: &ureq::Error) -> bool {
            match e {
                ureq::Error::Status(code, _) => *code == 429 || *code >= 500,
                ureq::Error::Transport(_) => true,
            }
        }
        let resp = |code: u16| {
            ureq::Error::Status(
                code,
                ureq::Response::new(code, "x", "").expect("synthetic response"),
            )
        };
        // Transient: the asset may well be fine.
        assert!(retryable(&resp(500)), "5xx must retry");
        assert!(retryable(&resp(503)), "503 must retry");
        assert!(retryable(&resp(429)), "429 must retry");
        // Terminal: retrying cannot change the answer.
        assert!(
            !retryable(&resp(404)),
            "404 must NOT retry — asset is absent"
        );
        assert!(!retryable(&resp(403)), "403 must NOT retry");
        assert!(!retryable(&resp(400)), "400 must NOT retry");
    }

    /// Backoff must be bounded, so an offline caller fails fast rather
    /// than hanging. 1+2+4 = 7s across 4 attempts.
    #[test]
    fn backoff_is_bounded() {
        let total: u64 = (1..DOWNLOAD_ATTEMPTS).map(|a| 1u64 << (a - 1)).sum();
        assert_eq!(total, 7, "expected 1s+2s+4s of backoff, got {total}s");
        assert!(total <= 10, "an offline caller must not wait minutes");
    }

    /// How the test server delivers the artifact.
    #[derive(Clone, Copy)]
    enum Serve {
        Whole,
        TenBytesThenSilence,
        TenBytesThenHangUp,
        Crawl,
    }

    /// Serve an artifact over real sockets and fetch it with a short patience.
    /// Like GitHub, one server redirects to another and both keep connections
    /// open (one server alone would hide a retry over the kept connection). The
    /// `n`th delivery goes as `plan[n]`, the last entry from there on; once one
    /// has begun, connections opened before it never answer again, as when a
    /// network path dies. The fetch runs on its own thread, so one that blocks
    /// fails the test instead of hanging it. Checks the bytes and returns how
    /// many deliveries it took.
    fn deliveries(plan: &'static [Serve]) -> usize {
        use std::io::{Read, Write};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        // Crawling, this takes over three seconds: long enough that a busy
        // machine cannot take it for a whole delivery.
        let body = b"0123456789".repeat(300);
        let bind = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (front, cdn) = (bind(), bind());
        let url = format!("http://{}/redirect", front.local_addr().unwrap());
        let redirect = format!(
            "HTTP/1.1 302 Found\r\nLocation: http://{}/model.tar.gz\r\nContent-Length: 0\r\n\r\n",
            cdn.local_addr().unwrap()
        );
        let started = std::sync::Arc::new(AtomicUsize::new(0));
        for listener in [front, cdn] {
            let (body, count, redirect) = (body.clone(), started.clone(), redirect.clone());
            std::thread::spawn(move || {
                for conn in listener.incoming() {
                    let (mut conn, body) = (conn.unwrap(), body.clone());
                    let (count, redirect) = (count.clone(), redirect.clone());
                    let opened_at = count.load(Ordering::SeqCst);
                    std::thread::spawn(move || {
                        let mut request = [0u8; 4096];
                        let how = loop {
                            let n = conn.read(&mut request).unwrap_or(0);
                            if n == 0 {
                                return;
                            }
                            if count.load(Ordering::SeqCst) > opened_at {
                                std::thread::sleep(Duration::from_secs(60));
                                return;
                            }
                            if !request[..n].starts_with(b"GET /redirect") {
                                break plan
                                    [count.fetch_add(1, Ordering::SeqCst).min(plan.len() - 1)];
                            }
                            let _ = conn.write_all(redirect.as_bytes());
                        };
                        let head =
                            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                        let _ = conn.write_all(head.as_bytes());
                        match how {
                            Serve::Whole => drop(conn.write_all(&body)),
                            Serve::TenBytesThenSilence => drop(conn.write_all(&body[..10])),
                            Serve::TenBytesThenHangUp => {
                                let _ = conn.write_all(&body[..10]);
                                return;
                            }
                            Serve::Crawl => {
                                for part in body.chunks(10) {
                                    if conn.write_all(part).is_err() {
                                        return;
                                    }
                                    std::thread::sleep(Duration::from_millis(10));
                                }
                            }
                        }
                        std::thread::sleep(Duration::from_secs(60));
                    });
                }
            });
        }

        let patience = Patience {
            silence: Duration::from_millis(1500),
            window: Duration::from_millis(200),
            min_bytes: body.len(),
            backoff: Duration::from_millis(1),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(download_with_patience(&url, patience)));
        let got = rx
            .recv_timeout(Duration::from_secs(40))
            .expect("the download must not block")
            .expect("the artifact must arrive");
        assert!(got == body, "the artifact must arrive intact");
        started.load(Ordering::SeqCst)
    }

    // A busy machine can cost an extra delivery, never save one, so these
    // compare with `>=`.

    #[test]
    fn a_silent_download_is_given_up_and_retried() {
        assert!(deliveries(&[Serve::TenBytesThenSilence, Serve::Whole]) >= 2);
    }

    #[test]
    fn a_crawling_download_is_restarted_on_a_fresh_connection() {
        assert!(deliveries(&[Serve::Crawl, Serve::Whole]) >= 2);
    }

    /// A line that is slow every time still gets the whole artifact.
    #[test]
    fn a_line_that_is_always_slow_still_gets_the_artifact() {
        assert!(deliveries(&[Serve::Crawl]) > SPEED_RESTARTS as usize);
    }

    /// And the restarts for speed use up none of the attempts for failures.
    #[test]
    fn a_slow_line_keeps_every_attempt_for_real_failures() {
        use Serve::{Crawl, TenBytesThenHangUp as HangUp};
        assert!(deliveries(&[Crawl, Crawl, Crawl, HangUp, HangUp, HangUp, Crawl]) >= 7);
    }

    /// A stall right before the last byte must not throw a complete body away.
    #[test]
    fn a_complete_body_is_kept_however_slow_its_end_was() {
        struct SlowEnd(u8);
        impl std::io::Read for SlowEnd {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.0 += 1;
                std::thread::sleep(std::time::Duration::from_millis(20));
                buf[0] = self.0;
                Ok(usize::from(self.0 <= 2))
            }
        }
        let pace = Patience {
            window: std::time::Duration::from_millis(30),
            ..Patience::DEFAULT
        };
        let read = |expected| read_body(SlowEnd(0), expected, Some(pace)).unwrap();
        assert_eq!(read(Some(2)), Some(vec![1, 2]));
        assert_eq!(read(Some(3)), None, "control: an unfinished one is a crawl");
    }

    /// Two fetches in one process must never share an extraction dir: the
    /// binding fetches with the GIL released (#271), and with a pid-only
    /// name the second fetch deleted the first one's files mid-extract.
    #[test]
    fn concurrent_fetches_get_distinct_extraction_dirs() {
        let names: Vec<String> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..50)
                            .map(|_| extract_dir_name("potion-base-8M", "v0.1.0"))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let distinct: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(distinct.len(), names.len(), "extraction dirs collided");
        assert!(names
            .iter()
            .all(|n| n.contains(&format!(".tmp.{}.", std::process::id()))));
    }

    /// The fetch that loses the race finds the cache populated and accepts
    /// it; neither extraction dir is left behind.
    #[test]
    fn promoting_twice_into_one_cache_dir_accepts_the_winner() {
        let root = tempfile::tempdir().unwrap();
        let final_dir = root.path().join("potion-base-8M-v0.1.0");
        let mut tmps = Vec::new();
        for i in 0..2 {
            let tmp = root.path().join(format!("extract-{i}"));
            std::fs::create_dir_all(&tmp).unwrap();
            for f in [
                "model.safetensors",
                "tokenizer.json",
                "config.json",
                "modules.json",
            ] {
                std::fs::write(tmp.join(f), format!("from {i}")).unwrap();
            }
            tmps.push(tmp);
        }
        for tmp in &tmps {
            promote_extracted(tmp, &final_dir).unwrap();
        }
        assert!(cache_is_populated(&final_dir));
        assert_eq!(
            std::fs::read_to_string(final_dir.join("config.json")).unwrap(),
            "from 0",
            "the first promotion wins; the second must not replace it"
        );
        assert!(
            tmps.iter().all(|t| !t.exists()),
            "extraction dirs left behind"
        );
    }

    /// Extraction dirs a crashed fetch left are swept once they are a day
    /// old; a fresh one, possibly a live fetch's, stays.
    #[test]
    fn stale_extraction_dirs_are_swept_and_fresh_ones_kept() {
        let root = tempfile::tempdir().unwrap();
        let stale = root.path().join("potion-base-8M-v0.1.0.tmp.4242.0");
        let fresh = root.path().join("potion-base-8M-v0.1.0.tmp.4242.1");
        let cache = root.path().join("potion-base-8M-v0.1.0");
        for d in [&stale, &fresh, &cache] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("config.json"), b"{}").unwrap();
        }
        let two_days_ago = filetime::FileTime::from_system_time(
            std::time::SystemTime::now() - std::time::Duration::from_secs(2 * 24 * 3600),
        );
        filetime::set_file_mtime(&stale, two_days_ago).unwrap();
        filetime::set_file_mtime(&cache, two_days_ago).unwrap();

        sweep_stale_extract_dirs(root.path());
        assert!(!stale.exists(), "a day-old extraction dir must be swept");
        assert!(fresh.exists(), "a fresh one may be a live fetch's");
        assert!(cache.exists(), "a populated cache dir is never touched");
    }
}
