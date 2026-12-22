//! Check snapshot files against the bundled list of known-good SHA-256 digests.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::types::ModelDir;

/// `assets/models.json`: files of revisions this crate was validated against.
pub(crate) const KNOWN: &str = include_str!("../../assets/models.json");

#[derive(Deserialize)]
struct Known {
    repo: String,
    revision: String,
    file: String,
    bytes: u64,
    sha256: String,
}

/// Check the files of a snapshot against the bundled known-good list
/// (`assets/models.json`), when the snapshot is a revision on that list.
///
/// Compares sizes, and with `thorough` also SHA-256 digests (several hundred
/// megabytes take a moment). Returns the files that were verified, which is
/// empty for revisions the list does not know, such as plain model folders.
/// Missing weights are [`Error::MissingFile`]; voices the list names but the
/// snapshot lacks are skipped. Any mismatch is [`Error::InvalidCheckpoint`].
pub fn verify(dir: &ModelDir, thorough: bool) -> Result<Vec<PathBuf>> {
    let Some((repo, revision)) = identity(dir) else { return Ok(Vec::new()) };
    let known: Vec<Known> = serde_json::from_str(KNOWN)?;
    let mut verified = Vec::new();
    let mut hashes = Vec::new();
    // Sizes first, then digests smallest first: cheap mismatches surface early.
    for item in known.iter().filter(|k| k.repo.eq_ignore_ascii_case(&repo) && k.revision == revision) {
        let path = dir.path.join(&item.file);
        let Ok(metadata) = std::fs::metadata(&path) else {
            if item.file.starts_with("voices/") {
                continue;
            }
            return Err(Error::MissingFile { model: dir.name(), file: item.file.clone() });
        };
        if metadata.len() != item.bytes {
            return Err(Error::checkpoint(format!(
                "{} {}: expected {} bytes, found {}",
                dir.name(),
                item.file,
                item.bytes,
                metadata.len()
            )));
        }
        hashes.push((item, path.clone()));
        verified.push(path);
    }
    if thorough {
        hashes.sort_by_key(|(item, _)| item.bytes);
        for (item, path) in hashes {
            let digest = sha256(&path)?;
            if digest != item.sha256 {
                return Err(Error::checkpoint(format!(
                    "{} {}: SHA-256 is {digest}, expected {}",
                    dir.name(),
                    item.file,
                    item.sha256
                )));
            }
        }
    }
    Ok(verified)
}

/// Repository id and commit of a hub-cache snapshot.
fn identity(dir: &ModelDir) -> Option<(String, String)> {
    let revision = dir.path.file_name()?.to_str()?.to_string();
    let snapshots = dir.path.parent()?;
    if snapshots.file_name()? != "snapshots" {
        return None;
    }
    let repo = match &dir.repo {
        Some(repo) => repo.clone(),
        None => super::cache::repo_id(snapshots.parent()?.file_name()?.to_str()?)?,
    };
    Some((repo, revision))
}

/// Lowercase hex SHA-256 of a file's contents.
pub(crate) fn sha256(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut chunk = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        digest.update(&chunk[..n]);
    }
    Ok(digest.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// Epi validates pinned weights and speaker styles on the first read. Retain
/// successful checks per process while the file size and mtime are unchanged.
/// Explicit `verify(..., true)` always reads the file again.
#[cfg(all(feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn verify_on_load(path: &Path) -> Result<()> {
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    use std::time::SystemTime;
    type Checks = HashMap<PathBuf, (u64, SystemTime)>;
    static PASSED: LazyLock<Mutex<Checks>> = LazyLock::new(Mutex::default);
    let Some(parent) = path.parent() else { return Ok(()) };
    let dir = if parent.ends_with("voices") { parent.parent().unwrap_or(parent) } else { parent };
    let Some(repo) = super::cache::snapshot_repo(dir) else { return Ok(()) };
    let known: Vec<Known> = serde_json::from_str(KNOWN)?;
    let Some(item) = known.iter().find(|item| {
        repo.eq_ignore_ascii_case(&item.repo) && dir.ends_with(&item.revision) && path == dir.join(&item.file)
    }) else {
        return Ok(());
    };
    let metadata = path.metadata()?;
    if metadata.len() != item.bytes {
        return Err(Error::checkpoint(format!(
            "{}: expected {} bytes, found {}",
            path.display(),
            item.bytes,
            metadata.len()
        )));
    }
    let stamp = metadata.modified().ok().map(|mtime| (metadata.len(), mtime));
    let passed = || PASSED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(stamp) = stamp
        && passed().get(path) == Some(&stamp)
    {
        return Ok(());
    }
    if sha256(path)? != item.sha256 {
        return Err(Error::checkpoint(format!("{}: SHA-256 mismatch", path.display())));
    }
    if let Some(stamp) = stamp {
        passed().insert(path.to_owned(), stamp);
    }
    Ok(())
}

#[cfg(all(test, feature = "mlx", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn pinned_files_are_checked_before_loading() {
    let root = tempfile::tempdir().unwrap();
    let known: Vec<Known> = serde_json::from_str(KNOWN).unwrap();
    for voice in [false, true] {
        let item = known.iter().find(|item| item.file.starts_with("voices/") == voice).unwrap();
        let path = root
            .path()
            .join(format!("models--{}", item.repo.replace('/', "--")))
            .join("snapshots")
            .join(&item.revision)
            .join(&item.file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let file = File::create(&path).unwrap();
        assert!(matches!(verify_on_load(&path), Err(Error::InvalidCheckpoint(_))));
        if voice {
            file.set_len(item.bytes).unwrap();
            assert!(matches!(verify_on_load(&path), Err(Error::InvalidCheckpoint(_))));
        }
    }
}
